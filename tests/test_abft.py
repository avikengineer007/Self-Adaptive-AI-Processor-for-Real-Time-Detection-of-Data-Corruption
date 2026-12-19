"""Tests for Algorithm-Based Fault Tolerance (ABFT)."""

import torch
import torch.nn as nn

from sapu.abft import abft_matmul
from sapu.protected_ops import ProtectedConv2d


def test_abft_clean_1000_cases() -> None:
    torch.manual_seed(1234)
    for _ in range(1000):
        m = int(torch.randint(2, 12, (1,)).item())
        k = int(torch.randint(2, 16, (1,)).item())
        n = int(torch.randint(2, 12, (1,)).item())
        a = torch.randn(m, k, dtype=torch.float32)
        b = torch.randn(k, n, dtype=torch.float32)
        res = abft_matmul(a, b)
        assert res.status == "clean"
        assert res.num_mismatch_rows == 0
        assert res.num_mismatch_cols == 0


def test_abft_single_error_located_and_corrected() -> None:
    torch.manual_seed(42)
    a = torch.randn(8, 12, dtype=torch.float32)
    b = torch.randn(12, 6, dtype=torch.float32)
    c_clean = a @ b
    c_bad = c_clean.clone()
    c_bad[3, 4] += 5.25

    res = abft_matmul(a, b, c=c_bad)
    assert res.status == "corrected"
    assert res.location == (3, 4)
    assert torch.allclose(res.corrected, c_clean, atol=1e-4, rtol=1e-4)


def test_abft_two_errors_uncorrectable() -> None:
    torch.manual_seed(7)
    a = torch.randn(8, 10, dtype=torch.float32)
    b = torch.randn(10, 6, dtype=torch.float32)
    c_bad = (a @ b).clone()
    c_bad[1, 2] += 4.0
    c_bad[5, 4] -= 3.5

    res = abft_matmul(a, b, c=c_bad)
    assert res.status == "uncorrectable"
    assert res.num_mismatch_rows >= 2 or res.num_mismatch_cols >= 2


def test_abft_nan_detected() -> None:
    torch.manual_seed(9)
    a = torch.randn(4, 6, dtype=torch.float32)
    b = torch.randn(6, 5, dtype=torch.float32)
    c_bad = (a @ b).clone()
    c_bad[2, 3] = float("nan")

    res = abft_matmul(a, b, c=c_bad)
    assert res.status == "uncorrectable"


def test_abft_conv2d_matches_nn_conv2d() -> None:
    torch.manual_seed(1234)
    conv = nn.Conv2d(3, 8, kernel_size=3, padding=1)
    pconv = ProtectedConv2d("conv", conv)
    x = torch.randn(4, 3, 14, 14, dtype=torch.float32)
    with torch.no_grad():
        ref = conv(x)
        out = pconv(x, mode="ABFT")
    assert torch.allclose(out, ref, atol=1e-5)
