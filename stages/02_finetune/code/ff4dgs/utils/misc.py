from torch import Tensor


def scaled_sigmoid(x: Tensor, bias: float, lo: float, hi: float) -> Tensor:
    """Sigmoid-map x into [lo, hi] with a learnable bias shift."""
    return (x + bias).sigmoid() * (hi - lo) + lo
