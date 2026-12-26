"""Opt-in LR rebasing after a full Lightning optimizer/scheduler restore."""
import copy
import json
import math
from pathlib import Path

from lightning.pytorch.callbacks import Callback

from ff4dgs.training.optimizer import Optimizer


def rebase_learning_rates(optimizer, scheduler, target_groups):
    """Keep moments and scheduler progress; change only group LR scales.

    Matching actual parameter identities and order is mandatory. We never remap
    optimizer moments or fall back to weights-only restoration.
    """
    expected = list(target_groups.items())
    if len(expected) != len(optimizer.param_groups):
        raise RuntimeError("Cannot rebase restored optimizer: parameter group count changed")
    for group, (_, parameters) in zip(optimizer.param_groups, expected):
        if [id(p) for p in group["params"]] != [id(p) for p in parameters]:
            raise RuntimeError("Cannot rebase restored optimizer: parameter group order changed")
    before = [{k: group[k] for k in ("lr", "initial_lr")} for group in optimizer.param_groups]
    bases = [float(rate) for rate, _ in expected]
    factors = [target / old["initial_lr"] for target, old in zip(bases, before)]
    state = copy.deepcopy(scheduler.state_dict())
    def scale_lr_lists(node):
        if not isinstance(node, dict):
            return
        for key, value in node.items():
            if key in ("base_lrs", "_last_lr"):
                if len(value) != len(factors):
                    raise RuntimeError("Restored scheduler LR group count does not match optimizer")
                node[key] = [float(v) * scale for v, scale in zip(value, factors)]
            elif isinstance(value, dict):
                scale_lr_lists(value)
            elif isinstance(value, list):
                for child in value:
                    scale_lr_lists(child)
    scale_lr_lists(state)
    for group, target, factor in zip(optimizer.param_groups, bases, factors):
        group["lr"] *= factor
        group["initial_lr"] = target
    scheduler.load_state_dict(state)
    for group, scheduled in zip(optimizer.param_groups, scheduler.get_last_lr()):
        if not math.isclose(group["lr"], scheduled, rel_tol=1e-12, abs_tol=1e-18):
            raise RuntimeError("Restored optimizer and scheduler LR values disagree after rebasing")
    return dict(before=before, target_base_lrs=bases, factors=factors,
                after=[{k: group[k] for k in ("lr", "initial_lr")} for group in optimizer.param_groups],
                scheduler_last_epoch=scheduler.last_epoch,
                optimizer_state_entries=len(optimizer.state))


class RebaseRestoredLearningRates(Callback):
    """on_train_start runs after restore_training_state in installed Lightning."""
    def __init__(self, optimizer_cfg, output_dir):
        self.optimizer_cfg = optimizer_cfg
        self.output_dir = Path(output_dir)

    def on_train_start(self, trainer, pl_module):
        if not trainer.ckpt_path or trainer.global_step <= 0:
            raise RuntimeError("LR rebasing requires an actual full-state checkpoint resume")
        if len(trainer.optimizers) != 1 or len(trainer.lr_scheduler_configs) != 1:
            raise RuntimeError("LR rebasing currently requires one optimizer and one scheduler")
        groups = Optimizer._assign_lr_groups(self, pl_module)
        report = rebase_learning_rates(trainer.optimizers[0], trainer.lr_scheduler_configs[0].scheduler, groups)
        report.update(global_step=trainer.global_step, checkpoint=str(trainer.ckpt_path),
                      group_parameter_counts=[len(parameters) for parameters in groups.values()])
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "restored_lr_rebase.json").write_text(json.dumps(report, indent=2) + "\n")
        print("Restored optimizer LR rebased: " + json.dumps(report), flush=True)

    @property
    def cfg(self):
        return self.optimizer_cfg
