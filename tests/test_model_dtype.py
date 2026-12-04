"""pick_dtype keys on the device type, so an indexed device gets the same
dtype as the bare one (an indexed "cuda:0" used to fall through to fp32)."""

import torch

from server.model import pick_dtype


def test_indexed_devices_get_the_same_dtype_as_bare_ones():
    assert pick_dtype("cuda") == pick_dtype("cuda:0") == pick_dtype("cuda:1")
    assert pick_dtype("cuda:0") == torch.float16
    assert pick_dtype("mps") == pick_dtype("mps:0") == torch.float16
    assert pick_dtype("cpu") == torch.float32
