"""Algorithm-Based Fault Tolerance (ABFT) for matrix multiplication and Conv2d."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch


@dataclass
class ABFTResult:
    """Result of ABFT verification and optional single-element correction."""

    status: str  # "clean" | "corrected" | "uncorrectable"
    corrected: torch.Tensor
    num_mismatch_rows: int
    num_mismatch_cols: int
    location: Optional[Tuple[int, int]] = None
    row_mismatch_mask: Optional[torch.Tensor] = None
    col_mismatch_mask: Optional[torch.Tensor] = None


def abft_matmul(
    a: torch.Tensor,
    b: torch.Tensor,
    c: Optional[torch.Tensor] = None,
    eps_rel: float = 1e-4,
    eps_abs: float = 1e-3,
) -> ABFTResult:
    """Verify and optionally correct C = A @ B using 2D float64 checksums.

    Args:
        a: Left matrix (m, k) in float32.
        b: Right matrix (k, n) in float32.
        c: Optional precomputed (possibly corrupted) product (m, n). If None, computes A @ B.
        eps_rel: Relative tolerance factor.
        eps_abs: Absolute tolerance floor.
    """
    if c is None:
        c = a @ b

    if torch.isnan(c).any() or torch.isinf(c).any():
        return ABFTResult(
            status="uncorrectable",
            corrected=c,
            num_mismatch_rows=c.shape[0],
            num_mismatch_cols=c.shape[1],
            location=None,
        )

    a64 = a.to(torch.float64)
    b64 = b.to(torch.float64)
    c64 = c.to(torch.float64)

    m, _ = a64.shape
    _, n = b64.shape

    ones_row = torch.ones((1, m), dtype=torch.float64, device=a.device)
    ones_col = torch.ones((n, 1), dtype=torch.float64, device=a.device)

    a_sum = ones_row @ a64  # (1, k)
    b_sum = b64 @ ones_col  # (k, 1)

    expected_col_sums = (a_sum @ b64).squeeze(0)  # (n,)
    expected_row_sums = (a64 @ b_sum).squeeze(1)  # (m,)

    actual_col_sums = c64.sum(dim=0)  # (n,)
    actual_row_sums = c64.sum(dim=1)  # (m,)

    row_scale = c64.abs().sum(dim=1)
    col_scale = c64.abs().sum(dim=0)

    row_tol = eps_rel * row_scale + eps_abs
    col_tol = eps_rel * col_scale + eps_abs

    row_diff = actual_row_sums - expected_row_sums
    col_diff = actual_col_sums - expected_col_sums

    row_mismatch = row_diff.abs() > row_tol
    col_mismatch = col_diff.abs() > col_tol

    n_bad_rows = int(row_mismatch.sum().item())
    n_bad_cols = int(col_mismatch.sum().item())

    if n_bad_rows == 0 and n_bad_cols == 0:
        return ABFTResult(
            status="clean",
            corrected=c,
            num_mismatch_rows=0,
            num_mismatch_cols=0,
            location=None,
            row_mismatch_mask=row_mismatch,
            col_mismatch_mask=col_mismatch,
        )

    if n_bad_rows == 1 and n_bad_cols == 1:
        i = int(torch.nonzero(row_mismatch, as_tuple=False)[0].item())
        j = int(torch.nonzero(col_mismatch, as_tuple=False)[0].item())
        c_corr = c.clone()
        corr_val = c64[i, j] - row_diff[i]
        c_corr[i, j] = corr_val.to(c.dtype)

        # Re-verify after correction
        c_corr64 = c_corr.to(torch.float64)
        new_row_diff = (c_corr64.sum(dim=1) - expected_row_sums).abs()
        new_col_diff = (c_corr64.sum(dim=0) - expected_col_sums).abs()
        new_row_tol = eps_rel * c_corr64.abs().sum(dim=1) + eps_abs
        new_col_tol = eps_rel * c_corr64.abs().sum(dim=0) + eps_abs

        if (new_row_diff <= new_row_tol).all() and (new_col_diff <= new_col_tol).all():
            return ABFTResult(
                status="corrected",
                corrected=c_corr,
                num_mismatch_rows=1,
                num_mismatch_cols=1,
                location=(i, j),
                row_mismatch_mask=row_mismatch,
                col_mismatch_mask=col_mismatch,
            )

    return ABFTResult(
        status="uncorrectable",
        corrected=c,
        num_mismatch_rows=n_bad_rows,
        num_mismatch_cols=n_bad_cols,
        location=None,
        row_mismatch_mask=row_mismatch,
        col_mismatch_mask=col_mismatch,
    )


def abft_batched(
    a_batch: torch.Tensor,
    b: torch.Tensor,
    c_batch: torch.Tensor,
    eps_rel: float = 1e-4,
    eps_abs: float = 1e-3,
) -> Tuple[torch.Tensor, List[ABFTResult]]:
    """Run ABFT per sample for batched A (N, m, k), shared B (k, n), C (N, m, n)."""
    results: List[ABFTResult] = []
    out = c_batch.clone()
    for idx in range(a_batch.shape[0]):
        res = abft_matmul(
            a_batch[idx], b, c_batch[idx], eps_rel=eps_rel, eps_abs=eps_abs
        )
        out[idx] = res.corrected
        results.append(res)
    return out, results
