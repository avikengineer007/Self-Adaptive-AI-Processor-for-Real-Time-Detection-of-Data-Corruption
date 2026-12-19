"""Tests for ProtectedModel engine across all protection modes."""

import torch

from sapu.engine import ProtectedModel
from sapu.model import SmallCNN


def test_engine_clean_matches_plain_model_all_modes() -> None:
    torch.manual_seed(1234)
    base = SmallCNN()
    base.eval()
    x = torch.randn(8, 1, 28, 28)

    with torch.no_grad():
        ref = base(x)

    pm = ProtectedModel(base)
    for mode in ["NONE", "BOUNDS_ONLY", "STATIC_ABFT", "ABFT_DMR", "TMR", "TMR_CLASS_VOTE", "ADAPTIVE"]:
        pm.reset_run()
        pm.set_static_mode(mode)
        out = pm.predict(x)
        if mode == "TMR_CLASS_VOTE":
            assert torch.equal(out.argmax(dim=1), ref.argmax(dim=1))
        else:
            assert torch.allclose(out, ref, atol=1e-5), f"Mismatch in mode {mode}"


def test_tmr_replicas_independent() -> None:
    """Verify TMR replicas receive independent fault draws and a single-replica fault is outvoted."""
    from sapu.faults import FaultInjector

    torch.manual_seed(1234)
    base = SmallCNN()
    base.eval()
    x = torch.randn(4, 1, 28, 28)
    with torch.no_grad():
        clean_logits = base(x)

    pm = ProtectedModel(base)
    pm.set_static_mode("TMR")
    inj = FaultInjector(seed=1234)

    # High fault rate: 3 replicas should get different fault sets across the 3 runs
    with inj.active(pm, rate=4.0, kind="bitflip_activation", bit_position="exponent"):
        _ = pm.predict(x)
    assert len(inj.fault_log) >= 3
    # At least two distinct element_index/bit pairs across the logged faults
    unique_faults = {(ev["layer"], ev["element_index"], ev["bit"]) for ev in inj.fault_log}
    assert len(unique_faults) > 1

    # Single fault in one replica only -> median outvotes it cleanly
    pm.reset_run()
    pm.set_static_mode("TMR")
    call_count = {"n": 0}
    orig_fc2 = pm.ops[-1][1]

    def single_replica_fault(t: torch.Tensor) -> torch.Tensor:
        call_count["n"] += 1
        if call_count["n"] == 2:
            bad = t.clone()
            bad[:, 0] += 1e6
            return bad
        return t

    orig_fc2.fault_hook = single_replica_fault
    out = pm.predict(x)
    orig_fc2.fault_hook = None
    assert torch.allclose(out, clean_logits, atol=1e-5)
    assert pm.last_batch_flagged is not None and pm.last_batch_flagged.all()
