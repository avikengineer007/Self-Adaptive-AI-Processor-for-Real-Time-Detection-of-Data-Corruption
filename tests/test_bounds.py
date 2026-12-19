"""Tests for activation bounds clamping and flagging."""

import torch

from sapu.bounds import clamp_and_flag


def test_bounds_clamp_out_of_range_and_nan() -> None:
    x = torch.tensor([-5.0, 0.5, 2.0, 10.0, float("nan"), float("inf")], dtype=torch.float32)
    clamped, mask = clamp_and_flag(x, lo=-1.0, hi=3.0)

    assert mask.tolist() == [True, False, False, True, True, True]
    expected = torch.tensor([-1.0, 0.5, 2.0, 3.0, 0.0, 3.0], dtype=torch.float32)
    assert torch.equal(clamped, expected)


def test_bounds_in_range_untouched() -> None:
    x = torch.tensor([-0.5, 0.0, 1.25, 2.9], dtype=torch.float32)
    clamped, mask = clamp_and_flag(x, lo=-1.0, hi=3.0)
    assert not mask.any()
    assert torch.equal(clamped, x)
