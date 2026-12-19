"""Bit-exact NumPy golden model for SAPU-RTL."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

ABFT_CLEAN = 0
ABFT_CORRECTED = 1
ABFT_UNCORRECTABLE = 2
ABFT_CHECKSUM_FAULT = 3

PROT_L0_OFF = 0
PROT_L1_BOUNDS = 1
PROT_L2_ABFT = 2
PROT_L3_DMR = 3


def int8_matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Bit-exact INT8 matrix multiplication with INT32 accumulation."""
    a_i32 = a.astype(np.int32)
    b_i32 = b.astype(np.int32)
    return (a_i32 @ b_i32).astype(np.int32)


def compute_checksums(a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact 40-bit-safe (int64) expected row sums and col sums."""
    a_i64 = a.astype(np.int64)
    b_i64 = b.astype(np.int64)
    a_colsum = a_i64.sum(axis=0)  # (K,)
    b_rowsum = b_i64.sum(axis=1)  # (K,)
    colsum_exp = (a_colsum @ b_i64).astype(np.int64)  # (N,)
    rowsum_exp = (a_i64 @ b_rowsum).astype(np.int64)  # (N,)
    return rowsum_exp, colsum_exp


@dataclass
class GoldenABFTResult:
    status: int
    c_out: np.ndarray
    row_mismatch: np.ndarray
    col_mismatch: np.ndarray
    fault_row: int
    fault_col: int
    recompute_req: bool


def abft_check_and_correct(
    c_mat: np.ndarray,
    rowsum_exp: np.ndarray,
    colsum_exp: np.ndarray,
) -> GoldenABFTResult:
    """Exact integer ABFT check, classification, and single-element correction."""
    c64 = c_mat.astype(np.int64)
    row_act = c64.sum(axis=1)
    col_act = c64.sum(axis=0)

    row_delta = row_act - rowsum_exp
    col_delta = col_act - colsum_exp

    row_mismatch = row_delta != 0
    col_mismatch = col_delta != 0

    r_indices = np.where(row_mismatch)[0]
    c_indices = np.where(col_mismatch)[0]
    r_cnt = len(r_indices)
    c_cnt = len(c_indices)

    c_out = c_mat.astype(np.int32).copy()

    if r_cnt == 0 and c_cnt == 0:
        return GoldenABFTResult(
            status=ABFT_CLEAN,
            c_out=c_out,
            row_mismatch=row_mismatch,
            col_mismatch=col_mismatch,
            fault_row=0,
            fault_col=0,
            recompute_req=False,
        )

    if (r_cnt > 0 and c_cnt == 0) or (r_cnt == 0 and c_cnt > 0):
        return GoldenABFTResult(
            status=ABFT_CHECKSUM_FAULT,
            c_out=c_out,
            row_mismatch=row_mismatch,
            col_mismatch=col_mismatch,
            fault_row=int(r_indices[-1]) if r_cnt > 0 else 0,
            fault_col=int(c_indices[-1]) if c_cnt > 0 else 0,
            recompute_req=False,
        )

    if r_cnt == 1 and c_cnt == 1 and row_delta[r_indices[0]] == col_delta[c_indices[0]]:
        ri = int(r_indices[0])
        ci = int(c_indices[0])
        c_out[ri, ci] = np.int32(int(c_out[ri, ci]) - int(row_delta[ri]))
        return GoldenABFTResult(
            status=ABFT_CORRECTED,
            c_out=c_out,
            row_mismatch=row_mismatch,
            col_mismatch=col_mismatch,
            fault_row=ri,
            fault_col=ci,
            recompute_req=False,
        )

    return GoldenABFTResult(
        status=ABFT_UNCORRECTABLE,
        c_out=c_out,
        row_mismatch=row_mismatch,
        col_mismatch=col_mismatch,
        fault_row=int(r_indices[-1]) if r_cnt > 0 else 0,
        fault_col=int(c_indices[-1]) if c_cnt > 0 else 0,
        recompute_req=True,
    )


def bounds_clamp(
    data: np.ndarray, lo: int, hi: int, en: bool = True
) -> Tuple[np.ndarray, np.ndarray]:
    """Bit-exact range clamp and violation mask."""
    arr = data.astype(np.int32).copy()
    if not en:
        return arr, np.zeros(arr.shape, dtype=bool)
    mask = (arr < lo) | (arr > hi)
    clamped = np.clip(arr, lo, hi).astype(np.int32)
    return clamped, mask


class GoldenController:
    """Bit-exact model of adaptive_ctrl.sv."""

    def __init__(
        self,
        floor_level: int = PROT_L1_BOUNDS,
        ceiling_level: int = PROT_L3_DMR,
        decay_shift: int = 3,
        escalate_thresh: int = 300,
        hysteresis: int = 100,
        deescalate_clean_target: int = 8,
        energy_budget_en: bool = False,
        energy_max_level: int = PROT_L3_DMR,
    ) -> None:
        self.floor_level = floor_level
        self.ceiling_level = ceiling_level
        self.decay_shift = decay_shift
        self.escalate_thresh = escalate_thresh
        self.hysteresis = hysteresis
        self.deescalate_clean_target = deescalate_clean_target
        self.energy_budget_en = energy_budget_en
        self.energy_max_level = energy_max_level

        self.level = PROT_L1_BOUNDS
        self.fault_est = 0
        self.consec_clean = 0

    def eff_ceiling(self) -> int:
        c = self.ceiling_level
        if self.energy_budget_en and self.energy_max_level < c:
            c = self.energy_max_level
        return max(c, self.floor_level)

    def step(
        self,
        abft_status: int,
        bounds_flagged: bool = False,
        dmr_mismatch: bool = False,
    ) -> int:
        detected = (abft_status != ABFT_CLEAN) or bounds_flagged or dmr_mismatch
        decayed = self.fault_est - (self.fault_est >> self.decay_shift)
        if detected:
            next_est = min(0xFFFF, decayed + 256)
            self.consec_clean = 0
        else:
            next_est = min(0xFFFF, decayed)
            self.consec_clean = min(0xFFFF, self.consec_clean + 1)

        self.fault_est = next_est
        eff_ceil = self.eff_ceiling()
        deesc_thresh = max(0, self.escalate_thresh - self.hysteresis)

        if next_est >= self.escalate_thresh and self.level < eff_ceil:
            self.level += 1
            self.consec_clean = 0
        elif (
            not detected
            and self.consec_clean >= self.deescalate_clean_target
            and next_est <= deesc_thresh
            and self.level > self.floor_level
        ):
            self.level -= 1
            self.consec_clean = 0
        elif self.level > eff_ceil:
            self.level = eff_ceil
        elif self.level < self.floor_level:
            self.level = self.floor_level

        return self.level
