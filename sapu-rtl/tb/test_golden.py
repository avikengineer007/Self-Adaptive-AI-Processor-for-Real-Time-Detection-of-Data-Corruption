"""Standalone unit tests for tb/golden.py against plain NumPy."""

import numpy as np

from golden import (
    ABFT_CHECKSUM_FAULT,
    ABFT_CLEAN,
    ABFT_CORRECTED,
    ABFT_UNCORRECTABLE,
    abft_check_and_correct,
    compute_checksums,
    int8_matmul,
)


def test_golden_matmul_matches_plain_numpy() -> None:
    rng = np.random.default_rng(1234)
    for _ in range(100):
        k = int(rng.integers(1, 65))
        a = rng.integers(-128, 128, size=(8, k), dtype=np.int8)
        b = rng.integers(-128, 128, size=(k, 8), dtype=np.int8)
        ref = (a.astype(np.int64) @ b.astype(np.int64)).astype(np.int32)
        assert np.array_equal(int8_matmul(a, b), ref)


def test_golden_double_fault_and_same_row_fault() -> None:
    rng = np.random.default_rng(1234)
    a = rng.integers(-128, 128, size=(8, 8), dtype=np.int8)
    b = rng.integers(-128, 128, size=(8, 8), dtype=np.int8)
    c = int8_matmul(a, b)
    re, ce = compute_checksums(a, b)

    # Two faults in different rows and columns -> UNCORRECTABLE
    c_diff = c.copy()
    c_diff[1, 2] += 50
    c_diff[4, 6] -= 30
    assert abft_check_and_correct(c_diff, re, ce).status == ABFT_UNCORRECTABLE

    # Two faults in the same row -> UNCORRECTABLE (2 cols mismatch)
    c_same_row = c.copy()
    c_same_row[2, 1] += 25
    c_same_row[2, 5] -= 15
    assert abft_check_and_correct(c_same_row, re, ce).status == ABFT_UNCORRECTABLE

    # Checksum-lane fault -> CHECKSUM_FAULT with C untouched
    re_bad = re.copy()
    re_bad[3] += 100
    res_chk = abft_check_and_correct(c, re_bad, ce)
    assert res_chk.status == ABFT_CHECKSUM_FAULT
    assert np.array_equal(res_chk.c_out, c)
