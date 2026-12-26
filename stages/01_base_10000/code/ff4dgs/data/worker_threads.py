"""Limit CPU libraries inside DataLoader workers, never in the trainer process."""
import ctypes
import os
from pathlib import Path

import torch


def configure_worker_threads(torch_threads, opencv_threads, blas_threads):
    for value in (torch_threads, opencv_threads, blas_threads):
        if value is not None and value < 1:
            raise ValueError("worker thread limits must be positive or null")
    if torch_threads is not None:
        torch.set_num_threads(torch_threads)
    if opencv_threads is not None:
        import cv2
        cv2.setNumThreads(opencv_threads)
    if blas_threads is None:
        return
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = str(blas_threads)
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        # NumPy/SciPy may already have loaded BLAS before worker_init_fn. Support
        # their OpenBLAS and MKL runtimes without requiring a new dependency.
        if not Path("/proc/self/maps").exists():
            return
        paths = {line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
                 if line.split()[-1].startswith("/") and ("openblas" in line.lower() or "mkl_rt" in line.lower())}
        for path in paths:
            lib = ctypes.CDLL(path)
            for symbol in ("openblas_set_num_threads", "openblas_set_num_threads64_",
                           "scipy_openblas_set_num_threads", "scipy_openblas_set_num_threads64_",
                           "MKL_Set_Num_Threads", "mkl_set_num_threads"):
                fn = getattr(lib, symbol, None)
                if fn is not None:
                    fn.argtypes = [ctypes.c_int]; fn.restype = None
                    fn(blas_threads)
                    break
    else:
        threadpool_limits(limits=blas_threads)
