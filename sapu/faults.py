"""Software fault injector operating on float32 tensors via int32 bit views."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch


BitPosType = Optional[Union[int, str]]


def _resolve_bit_position(bit_position: BitPosType, rng: np.random.Generator) -> int:
    """Resolve bit_position specification into a concrete bit index in [0, 31]."""
    if bit_position is None or bit_position == "random":
        return int(rng.integers(0, 32))
    if isinstance(bit_position, int):
        if not 0 <= bit_position <= 31:
            raise ValueError(f"bit_position int must be in [0, 31], got {bit_position}")
        return bit_position
    if bit_position == "exponent":
        return int(rng.integers(23, 31))
    if bit_position == "mantissa":
        return int(rng.integers(0, 23))
    if bit_position == "sign":
        return 31
    raise ValueError(f"Unknown bit_position: {bit_position!r}")


def _bit_mask_int32(bit: int) -> int:
    """Return signed 32-bit integer mask with only `bit` set."""
    return int(np.uint32(1 << bit).view(np.int32))


def flip_bit_float32(
    tensor: torch.Tensor,
    flat_index: int,
    bit: int,
) -> Tuple[torch.Tensor, float, float]:
    """Return a cloned tensor with one bit flipped at `flat_index`."""
    out = tensor.clone().contiguous()
    int_view = out.view(torch.int32).view(-1)
    orig_val = float(out.view(-1)[flat_index].item())
    mask = _bit_mask_int32(bit)
    int_view[flat_index] = int_view[flat_index] ^ mask
    corr_val = float(out.view(-1)[flat_index].item())
    return out, orig_val, corr_val


def stuck_at_float32(
    tensor: torch.Tensor,
    flat_index: int,
    bit: int,
    value: int,
) -> Tuple[torch.Tensor, float, float]:
    """Return a cloned tensor with `bit` at `flat_index` forced to 0 or 1."""
    out = tensor.clone().contiguous()
    int_view = out.view(torch.int32).view(-1)
    orig_val = float(out.view(-1)[flat_index].item())
    mask = _bit_mask_int32(bit)
    if value == 1:
        int_view[flat_index] = int_view[flat_index] | mask
    else:
        int_view[flat_index] = int_view[flat_index] & (~mask)
    corr_val = float(out.view(-1)[flat_index].item())
    return out, orig_val, corr_val


class FaultInjector:
    """Bit-level fault injector for ProtectedModel layers."""

    def __init__(self, seed: int = 1234, detector_fault_prob: float = 0.0) -> None:
        self.seed = seed
        self.detector_fault_prob = detector_fault_prob
        self.rng = np.random.default_rng(seed)
        self.fault_log: List[Dict[str, Any]] = []
        self._active = False
        self._rate = 0.0
        self._kind = "bitflip_activation"
        self._bit_position: BitPosType = None
        self._layer_filter: Optional[List[str]] = None
        self._num_active_layers = 4

    def reset_rng(self, seed: Optional[int] = None) -> None:
        """Reset internal RNG and clear fault log."""
        self.rng = np.random.default_rng(self.seed if seed is None else seed)
        self.fault_log.clear()

    def clear_log(self) -> None:
        """Clear logged fault events."""
        self.fault_log.clear()

    def _should_inject_layer(self, layer_name: str) -> bool:
        if not self._active or self._rate <= 0.0:
            return False
        if self._layer_filter is not None and layer_name not in self._layer_filter:
            return False
        return True

    def _sample_count(self, rate_per_layer: float) -> int:
        if rate_per_layer <= 0.0:
            return 0
        return int(self.rng.poisson(rate_per_layer))

    def inject_activation_tensor(
        self,
        tensor: torch.Tensor,
        layer_name: str,
    ) -> Tuple[torch.Tensor, bool]:
        """Inject activation/output faults into `tensor` (batched or single).

        Returns:
            (possibly_corrupted_tensor, any_fault_injected_in_tensor)
        """
        if not self._should_inject_layer(layer_name):
            return tensor, False
        if self._kind == "bitflip_weight":
            return tensor, False

        rate_per_layer = self._rate / max(1, self._num_active_layers)
        if tensor.dim() == 0:
            return tensor, False

        batch_size = tensor.shape[0]
        out = tensor
        cloned = False
        injected_any = False

        for b in range(batch_size):
            n_events = self._sample_count(rate_per_layer)
            if n_events == 0:
                continue
            if self.detector_fault_prob > 0.0 and self.rng.random() < self.detector_fault_prob:
                # Fault hit detector checksum instead of data tensor
                continue
            if not cloned:
                out = tensor.clone().contiguous()
                cloned = True
            sample_view = out[b].contiguous()
            numel = sample_view.numel()
            if numel == 0:
                continue

            for _ in range(n_events):
                if self._kind == "bitflip_activation":
                    idx = int(self.rng.integers(0, numel))
                    bit = _resolve_bit_position(self._bit_position, self.rng)
                    sample_view, orig_v, corr_v = flip_bit_float32(sample_view, idx, bit)
                    self.fault_log.append(
                        {
                            "layer": layer_name,
                            "element_index": (b, idx),
                            "bit": bit,
                            "original_value": orig_v,
                            "corrupted_value": corr_v,
                            "kind": self._kind,
                        }
                    )
                    injected_any = True
                elif self._kind == "multi_bit":
                    k = int(self.rng.integers(2, 5))
                    for _ in range(k):
                        idx = int(self.rng.integers(0, numel))
                        bit = _resolve_bit_position(self._bit_position, self.rng)
                        sample_view, orig_v, corr_v = flip_bit_float32(sample_view, idx, bit)
                        self.fault_log.append(
                            {
                                "layer": layer_name,
                                "element_index": (b, idx),
                                "bit": bit,
                                "original_value": orig_v,
                                "corrupted_value": corr_v,
                                "kind": self._kind,
                            }
                        )
                    injected_any = True
                elif self._kind == "stuck_at":
                    idx = int(self.rng.integers(0, numel))
                    bit = _resolve_bit_position(self._bit_position, self.rng)
                    val = int(self.rng.integers(0, 2))
                    sample_view, orig_v, corr_v = stuck_at_float32(sample_view, idx, bit, val)
                    self.fault_log.append(
                        {
                            "layer": layer_name,
                            "element_index": (b, idx),
                            "bit": bit,
                            "original_value": orig_v,
                            "corrupted_value": corr_v,
                            "kind": self._kind,
                        }
                    )
                    injected_any = True
                else:
                    raise ValueError(f"Unknown fault kind: {self._kind!r}")
            out[b] = sample_view

        return out, injected_any

    def maybe_corrupt_weight(
        self,
        weight: torch.Tensor,
        layer_name: str,
    ) -> Tuple[torch.Tensor, bool]:
        """Return a temporarily corrupted clone of `weight` for one inference/call."""
        if not self._should_inject_layer(layer_name) or self._kind != "bitflip_weight":
            return weight, False
        rate_per_layer = self._rate / max(1, self._num_active_layers)
        n_events = self._sample_count(rate_per_layer)
        if n_events == 0:
            return weight, False
        if self.detector_fault_prob > 0.0 and self.rng.random() < self.detector_fault_prob:
            return weight, False

        out = weight.clone().contiguous()
        numel = out.numel()
        for _ in range(n_events):
            idx = int(self.rng.integers(0, numel))
            bit = _resolve_bit_position(self._bit_position, self.rng)
            out, orig_v, corr_v = flip_bit_float32(out, idx, bit)
            self.fault_log.append(
                {
                    "layer": layer_name,
                    "element_index": idx,
                    "bit": bit,
                    "original_value": orig_v,
                    "corrupted_value": corr_v,
                    "kind": "bitflip_weight",
                }
            )
        return out, True

    def should_corrupt_checksum(self) -> bool:
        """Return True if a detector fault occurs on checksum computation."""
        if not self._active or self.detector_fault_prob <= 0.0 or self._rate <= 0.0:
            return False
        return bool(self.rng.random() < self.detector_fault_prob)

    @contextmanager
    def active(
        self,
        model: Any,
        rate: float = 0.5,
        kind: str = "bitflip_activation",
        bit_position: BitPosType = None,
        layer_filter: Optional[Sequence[str]] = None,
        detector_fault_prob: Optional[float] = None,
    ) -> Iterator["FaultInjector"]:
        """Install fault hooks on `model`'s protected ops for the duration of the block."""
        prev_state = (
            self._active,
            self._rate,
            self._kind,
            self._bit_position,
            self._layer_filter,
            self._num_active_layers,
            self.detector_fault_prob,
        )
        self._active = True
        self._rate = float(rate)
        self._kind = kind
        self._bit_position = bit_position
        self._layer_filter = list(layer_filter) if layer_filter is not None else None
        if detector_fault_prob is not None:
            self.detector_fault_prob = float(detector_fault_prob)

        ops = model.get_protected_ops() if hasattr(model, "get_protected_ops") else []
        if self._layer_filter is not None:
            self._num_active_layers = max(
                1, sum(1 for name, _ in ops if name in self._layer_filter)
            )
        else:
            self._num_active_layers = max(1, len(ops))

        prev_hooks: List[Tuple[Any, Any, Any]] = []
        for name, op in ops:
            prev_hooks.append((op, op.fault_hook, getattr(op, "weight_fault_hook", None)))
            op.fault_hook = lambda t, ln=name: self.inject_activation_tensor(t, ln)[0]
            op.weight_fault_hook = lambda w, ln=name: self.maybe_corrupt_weight(w, ln)[0]

        try:
            yield self
        finally:
            for op, fh, wfh in prev_hooks:
                op.fault_hook = fh
                op.weight_fault_hook = wfh
            (
                self._active,
                self._rate,
                self._kind,
                self._bit_position,
                self._layer_filter,
                self._num_active_layers,
                self.detector_fault_prob,
            ) = prev_state
