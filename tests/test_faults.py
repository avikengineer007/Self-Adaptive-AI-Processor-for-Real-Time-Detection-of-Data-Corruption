"""Tests for bit-level FaultInjector."""

import torch

from sapu.engine import ProtectedModel
from sapu.faults import FaultInjector, flip_bit_float32
from sapu.model import SmallCNN


def test_bitflip_changes_exact_bit() -> None:
    t = torch.tensor([1.5, -2.25, 0.75, 3.0], dtype=torch.float32)
    for bit in [0, 10, 23, 30, 31]:
        corrupted, _, _ = flip_bit_float32(t, flat_index=1, bit=bit)
        diff_bits = t.view(torch.int32) ^ corrupted.view(torch.int32)
        assert int(diff_bits[0].item()) == 0
        assert int(diff_bits[2].item()) == 0
        assert int(diff_bits[3].item()) == 0
        expected_mask = int((1 << bit) - (1 << 32)) if bit == 31 else (1 << bit)
        assert int(diff_bits[1].item()) == expected_mask


def test_weight_faults_restored_afterwards() -> None:
    torch.manual_seed(1234)
    base = SmallCNN()
    pm = ProtectedModel(base)
    pm.set_static_mode("NONE")
    orig_weights = {
        name: p.detach().clone() for name, p in base.named_parameters()
    }

    injector = FaultInjector(seed=1234)
    x = torch.randn(8, 1, 28, 28)
    with injector.active(pm, rate=4.0, kind="bitflip_weight", bit_position="exponent"):
        _ = pm.predict(x)

    for name, p in base.named_parameters():
        assert torch.equal(p, orig_weights[name]), f"Weight {name} was mutated!"


def test_same_seed_same_faults() -> None:
    torch.manual_seed(1234)
    pm1 = ProtectedModel(SmallCNN())
    pm1.set_static_mode("NONE")
    x = torch.randn(4, 1, 28, 28)

    inj1 = FaultInjector(seed=999)
    with inj1.active(pm1, rate=2.0, kind="bitflip_activation", bit_position="exponent"):
        out1 = pm1.predict(x)

    inj2 = FaultInjector(seed=999)
    with inj2.active(pm1, rate=2.0, kind="bitflip_activation", bit_position="exponent"):
        out2 = pm1.predict(x)

    assert torch.equal(out1, out2)
    assert inj1.fault_log == inj2.fault_log
