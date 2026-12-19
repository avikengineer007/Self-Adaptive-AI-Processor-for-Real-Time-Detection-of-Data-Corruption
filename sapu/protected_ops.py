"""Protected Linear and Conv2d wrappers supporting OFF, BOUNDS, ABFT, ABFT_DMR."""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from sapu.abft import abft_batched
from sapu.bounds import clamp_and_flag

DEFAULT_COSTS: Dict[str, float] = {
    "OFF": 1.0,
    "BOUNDS": 1.03,
    "ABFT": 1.25,
    "ABFT_DMR": 2.4,
    "recompute": 1.0,
}


class _BaseProtectedOp(nn.Module):
    """Base class for protected neural network operations."""

    def __init__(
        self,
        name: str,
        layer: nn.Module,
        post_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        bounds: Optional[Tuple[float, float]] = None,
        eps_rel: float = 1e-4,
        eps_abs: float = 1e-3,
        costs: Optional[Dict[str, float]] = None,
    ) -> None:
        super().__init__()
        self.name = name
        self.layer = layer
        self.post_fn = post_fn
        self.bounds = bounds
        self.eps_rel = eps_rel
        self.eps_abs = eps_abs
        self.costs = dict(DEFAULT_COSTS)
        if costs:
            self.costs.update(costs)

        self.fault_hook: Optional[Callable[[torch.Tensor], torch.Tensor]] = None
        self.weight_fault_hook: Optional[Callable[[torch.Tensor], torch.Tensor]] = None
        self.last_stats: Dict[str, Any] = {}
        self.last_sample_flagged: Optional[torch.Tensor] = None

    def _raw_matmul_tensors(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    def _finalize_output(self, c_batch: torch.Tensor, x_shape: Tuple[int, ...]) -> torch.Tensor:
        raise NotImplementedError

    def _run_abft_once(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, int, int, int, int, int]:
        """Run raw matmul + fault_hook + ABFT (with 1 recompute on uncorrectable)."""
        a_batch, b_mat, c_batch = self._raw_matmul_tensors(x)
        if self.fault_hook is not None:
            c_batch = self.fault_hook(c_batch)

        c_corr, results = abft_batched(
            a_batch, b_mat, c_batch, eps_rel=self.eps_rel, eps_abs=self.eps_abs
        )

        detections = 0
        corrections = 0
        uncorrectable = 0
        recomputes = 0
        residual_error = 0

        bad_indices = []
        for idx, res in enumerate(results):
            if res.status == "corrected":
                detections += 1
                corrections += 1
            elif res.status == "uncorrectable":
                detections += 1
                uncorrectable += 1
                bad_indices.append(idx)

        if bad_indices:
            recomputes += len(bad_indices)
            x_bad = x[bad_indices]
            a_re, b_re, c_re = self._raw_matmul_tensors(x_bad)
            if self.fault_hook is not None:
                c_re = self.fault_hook(c_re)
            c_re_corr, re_results = abft_batched(
                a_re, b_re, c_re, eps_rel=self.eps_rel, eps_abs=self.eps_abs
            )
            for pos, orig_idx in enumerate(bad_indices):
                res2 = re_results[pos]
                if res2.status == "corrected":
                    corrections += 1
                    c_corr[orig_idx] = c_re_corr[pos]
                elif res2.status == "uncorrectable":
                    residual_error += 1
                    c_corr[orig_idx] = c_re_corr[pos]
                else:
                    c_corr[orig_idx] = c_re_corr[pos]

        out = self._finalize_output(c_corr, tuple(x.shape))
        return out, detections, corrections, recomputes, uncorrectable, residual_error

    def _apply_bounds(self, out: torch.Tensor) -> Tuple[torch.Tensor, int, int]:
        """Apply bounds clamping if bounds are configured.

        Returns:
            (clamped_out, samples_flagged, total_elements_flagged)
        """
        if self.bounds is None:
            return out, 0, 0
        lo, hi = self.bounds
        clamped, mask = clamp_and_flag(out, lo, hi)
        n_elem = int(mask.sum().item())
        if n_elem == 0:
            return clamped, 0, 0
        per_sample = mask.view(mask.shape[0], -1).any(dim=1)
        n_samples = int(per_sample.sum().item())
        return clamped, n_samples, n_elem

    def forward(self, x: torch.Tensor, mode: str = "OFF") -> torch.Tensor:
        """Execute protected op in one of {OFF, BOUNDS, ABFT, ABFT_DMR}."""
        batch_size = int(x.shape[0])
        detections = 0
        corrections = 0
        recomputes = 0
        uncorrectable = 0
        residual_error = 0
        flagged_elements = 0
        bounds_flags = 0
        sample_flagged = torch.zeros(batch_size, dtype=torch.bool, device=x.device)

        if mode == "OFF":
            _, _, c_batch = self._raw_matmul_tensors(x)
            if self.fault_hook is not None:
                c_batch = self.fault_hook(c_batch)
            out = self._finalize_output(c_batch, tuple(x.shape))
            cost = self.costs["OFF"]

        elif mode == "BOUNDS":
            _, _, c_batch = self._raw_matmul_tensors(x)
            if self.fault_hook is not None:
                c_batch = self.fault_hook(c_batch)
            out = self._finalize_output(c_batch, tuple(x.shape))
            if self.bounds is not None:
                _, b_mask = clamp_and_flag(out, self.bounds[0], self.bounds[1])
                sample_flagged |= b_mask.view(batch_size, -1).any(dim=1)
            out, b_samples, b_elems = self._apply_bounds(out)
            bounds_flags = b_samples
            detections = b_samples
            flagged_elements = b_elems
            cost = self.costs["BOUNDS"]

        elif mode == "ABFT":
            a_batch, b_mat, c_batch = self._raw_matmul_tensors(x)
            if self.fault_hook is not None:
                c_batch = self.fault_hook(c_batch)
            c_corr, results = abft_batched(
                a_batch, b_mat, c_batch, eps_rel=self.eps_rel, eps_abs=self.eps_abs
            )
            bad_indices = []
            for idx, res in enumerate(results):
                if res.status == "corrected":
                    detections += 1
                    corrections += 1
                    sample_flagged[idx] = True
                elif res.status == "uncorrectable":
                    detections += 1
                    uncorrectable += 1
                    sample_flagged[idx] = True
                    bad_indices.append(idx)
            if bad_indices:
                recomputes += len(bad_indices)
                x_bad = x[bad_indices]
                a_re, b_re, c_re = self._raw_matmul_tensors(x_bad)
                if self.fault_hook is not None:
                    c_re = self.fault_hook(c_re)
                c_re_corr, re_results = abft_batched(
                    a_re, b_re, c_re, eps_rel=self.eps_rel, eps_abs=self.eps_abs
                )
                for pos, orig_idx in enumerate(bad_indices):
                    res2 = re_results[pos]
                    if res2.status == "corrected":
                        corrections += 1
                    elif res2.status == "uncorrectable":
                        residual_error += 1
                    c_corr[orig_idx] = c_re_corr[pos]
            out = self._finalize_output(c_corr, tuple(x.shape))
            if self.bounds is not None:
                _, b_mask = clamp_and_flag(out, self.bounds[0], self.bounds[1])
                sample_flagged |= b_mask.view(batch_size, -1).any(dim=1)
            out, b_samples, b_elems = self._apply_bounds(out)
            bounds_flags = b_samples
            flagged_elements = b_elems
            if b_samples > 0:
                detections = max(detections, int(sample_flagged.sum().item()))
            recomp_frac = recomputes / max(1, batch_size)
            cost = self.costs["ABFT"] + recomp_frac * self.costs["recompute"]

        elif mode == "ABFT_DMR":
            out1, d1, c1, r1, u1, res1 = self._run_abft_once(x)
            out2, d2, c2, r2, u2, res2 = self._run_abft_once(x)
            detections = max(d1, d2)
            corrections = c1 + c2
            recomputes = r1 + r2
            uncorrectable = u1 + u2
            residual_error = res1 + res2

            diff = (out1 - out2).abs()
            tol = 1e-3 + 1e-4 * torch.maximum(out1.abs(), out2.abs())
            mismatch = (diff > tol) | torch.isnan(diff) | torch.isinf(diff)
            sample_flagged |= mismatch.view(batch_size, -1).any(dim=1)
            if mismatch.any():
                out3, d3, c3, r3, u3, res3 = self._run_abft_once(x)
                detections = max(detections, d3, int(sample_flagged.sum().item()))
                corrections += c3
                recomputes += r3
                uncorrectable += u3
                residual_error += res3
                out = torch.median(torch.stack([out1, out2, out3], dim=0), dim=0).values
            else:
                out = out1

            if self.bounds is not None:
                _, b_mask = clamp_and_flag(out, self.bounds[0], self.bounds[1])
                sample_flagged |= b_mask.view(batch_size, -1).any(dim=1)
            out, b_samples, b_elems = self._apply_bounds(out)
            bounds_flags = b_samples
            flagged_elements = b_elems
            recomp_frac = recomputes / max(1, batch_size)
            cost = self.costs["ABFT_DMR"] + recomp_frac * self.costs["recompute"]

        else:
            raise ValueError(f"Unknown protection mode: {mode!r}")

        self.last_sample_flagged = sample_flagged

        self.last_stats = {
            "layer": self.name,
            "mode": mode,
            "batch_size": batch_size,
            "detections": detections,
            "bounds_flags": bounds_flags,
            "corrections": corrections,
            "recomputes": recomputes,
            "uncorrectable": uncorrectable,
            "residual_error": residual_error,
            "flagged_elements": flagged_elements,
            "simulated_cost": float(cost),
        }
        return out


class ProtectedLinear(_BaseProtectedOp):
    """Protected wrapper around nn.Linear."""

    def __init__(
        self,
        name: str,
        layer: nn.Linear,
        post_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        bounds: Optional[Tuple[float, float]] = None,
        eps_rel: float = 1e-4,
        eps_abs: float = 1e-3,
        costs: Optional[Dict[str, float]] = None,
    ) -> None:
        super().__init__(name, layer, post_fn, bounds, eps_rel, eps_abs, costs)

    def _raw_matmul_tensors(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        w = (
            self.weight_fault_hook(self.layer.weight)
            if self.weight_fault_hook is not None
            else self.layer.weight
        )
        a_batch = x.unsqueeze(1)  # (N, 1, in_features)
        b_mat = w.t()  # (in_features, out_features)
        c_batch = torch.matmul(a_batch, b_mat)  # (N, 1, out_features)
        return a_batch, b_mat, c_batch

    def _finalize_output(
        self, c_batch: torch.Tensor, x_shape: Tuple[int, ...]
    ) -> torch.Tensor:
        out = c_batch.squeeze(1)
        if self.layer.bias is not None:
            out = out + self.layer.bias
        if self.post_fn is not None:
            out = self.post_fn(out)
        return out


class ProtectedConv2d(_BaseProtectedOp):
    """Protected wrapper around nn.Conv2d using im2col unfold for ABFT."""

    def __init__(
        self,
        name: str,
        layer: nn.Conv2d,
        post_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        bounds: Optional[Tuple[float, float]] = None,
        eps_rel: float = 1e-4,
        eps_abs: float = 1e-3,
        costs: Optional[Dict[str, float]] = None,
    ) -> None:
        super().__init__(name, layer, post_fn, bounds, eps_rel, eps_abs, costs)

    def _raw_matmul_tensors(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        conv: nn.Conv2d = self.layer  # type: ignore[assignment]
        w = (
            self.weight_fault_hook(conv.weight)
            if self.weight_fault_hook is not None
            else conv.weight
        )
        x_unf = F.unfold(
            x,
            kernel_size=conv.kernel_size,
            dilation=conv.dilation,
            padding=conv.padding,
            stride=conv.stride,
        )  # (N, K, L)
        a_batch = x_unf.transpose(1, 2).contiguous()  # (N, L, K)
        b_mat = w.view(conv.out_channels, -1).t().contiguous()  # (K, C_out)
        c_batch = torch.matmul(a_batch, b_mat)  # (N, L, C_out)
        return a_batch, b_mat, c_batch

    def _finalize_output(
        self, c_batch: torch.Tensor, x_shape: Tuple[int, ...]
    ) -> torch.Tensor:
        conv: nn.Conv2d = self.layer  # type: ignore[assignment]
        n, _, h_in, w_in = x_shape
        kh, kw = conv.kernel_size
        pad_h, pad_w = conv.padding
        str_h, str_w = conv.stride
        dil_h, dil_w = conv.dilation
        h_out = (h_in + 2 * pad_h - dil_h * (kh - 1) - 1) // str_h + 1
        w_out = (w_in + 2 * pad_w - dil_w * (kw - 1) - 1) // str_w + 1

        out = c_batch.transpose(1, 2).contiguous().view(n, conv.out_channels, h_out, w_out)
        if conv.bias is not None:
            out = out + conv.bias.view(1, -1, 1, 1)
        if self.post_fn is not None:
            out = self.post_fn(out)
        return out
