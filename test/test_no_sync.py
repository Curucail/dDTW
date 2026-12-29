"""The forward and backward pass of the CUDA backend must not wait for the GPU."""

import functools
import warnings

import pytest
import torch

from ddtw.ddtw_variants import DTW, SDTW, partial_matching, smoothDTW, sparseDTW, subSDTW


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("cls", [SDTW, DTW, smoothDTW, sparseDTW, subSDTW, partial_matching,
                                 # 35 end conditions: sparsemin over more than 32 values (sparsemin_end_large)
                                 pytest.param(functools.partial(subSDTW, min_function="sparsemin"),
                                              id="subSDTW-sparsemin")])
def test_no_synchronization(cls):
    X = torch.rand(2, 24, 4, device="cuda", requires_grad=True)
    Y = torch.rand(2, 12, 4, device="cuda")
    model = cls(backend="cuda_cpp")
    model(X, Y).backward()  # build the extension and warm up

    torch.cuda.set_sync_debug_mode("error")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            model(X, Y).backward()
    finally:
        torch.cuda.set_sync_debug_mode("default")
