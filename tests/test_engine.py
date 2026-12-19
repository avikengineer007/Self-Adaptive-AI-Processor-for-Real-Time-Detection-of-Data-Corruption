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
    for mode in ["NONE", "BOUNDS_ONLY", "STATIC_ABFT", "ABFT_DMR", "TMR", "ADAPTIVE"]:
        pm.reset_run()
        pm.set_static_mode(mode)
        out = pm.predict(x)
        assert torch.allclose(out, ref, atol=1e-5), f"Mismatch in mode {mode}"
