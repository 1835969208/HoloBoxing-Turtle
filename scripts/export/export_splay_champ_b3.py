"""Reproducible Pass-3D Single-File ONNX Exporter for 4A_unified_v9_splay_deepsquat30s_champ.onnx."""
import os
import inspect, sys
from pathlib import Path
import onnx, torch

BASE = Path(os.environ.get("HOLOBOXING_ROOT", str(Path(__file__).resolve().parents[2])))
sys.path[:0] = [str(BASE / "HoloMotion"), str(BASE / "scripts"), str(Path(__file__).resolve().parents[2] / "src" / "turtle_boxing" / "legacy"), str(Path(__file__).resolve().parents[2] / "src" / "turtle_boxing")]
import fast_fused_v9_export as ffe
from fast_fused_v9_export import FastFusedUnifiedV9OnnxPolicy, _build_ramp_matrix
from unified_policy import load_unified_policy
from holoboxing.evaluation.runtime.model_contract import check_contract

fwd_src = inspect.getsource(FastFusedUnifiedV9OnnxPolicy.forward).replace(
    "prods = ramps_pad.index_select(1, self.prod_idx).reshape(B, 7, 7).prod(dim=-1)",
    "prods = ramps_pad.index_select(1, self.prod_idx).reshape(B, 8, 7).prod(dim=-1)",
).replace(
    "        g_brk = g_not_pin * torch.maximum(prods[:, 4:5], prods[:, 5:6])",
    "        g_brk = g_not_pin * torch.maximum(torch.maximum(prods[:, 4:5], prods[:, 5:6]), prods[:, 7:8])",
)
ns = dict(ffe.__dict__)
exec(
    "class SplayChampFusedV9(FastFusedUnifiedV9OnnxPolicy):\n"
    "    def __init__(self, src):\n"
    "        super().__init__(src)\n"
    "        specs = [\n"
    "            (0, -1, 0.52, 0.24), (6, -1, 0.40, 0.08), (6, +1, 0.26, 0.08), (7, -1, 0.24, 0.08),\n"
    "            (5, -1, 0.46, 0.12), (4, -1, 0.26, 0.10), (4, +1, -0.025, 0.045), (7, -1, 0.44, 0.14),\n"
    "            (4, +1, -0.060, 0.045), (3, -1, 0.90, 0.25), (5, -1, 0.32, 0.12), (4, -1, -0.02, 0.035),\n"
    "            (2, +1, -0.68, 0.10), (8, +1, -0.1, 0.4), (8, -1, 30.2, 0.6), (9, -1, 2.5, 1.0),\n"
    "            (0, +1, -0.48, 0.12), (3, -1, 3.5, 0.3), (0, +1, -0.58, 0.14), (1, +1, -0.14, 0.14),\n"
    "            (8, -1, 56.0, 0.5), (3, -1, 0.54, 0.08), (4, +1, -0.065, 0.035), (5, +1, -0.21, 0.05),\n"
    "        ]\n"
    "        p1 = len(specs)\n"
    "        prod_idx = [\n"
    "            0, 1, 2, 3, 4, 5, 6,\n"
    "            0, 7, 4, 5, 8, p1, p1,\n"
    "            0, 9, 10, 11, p1, p1, p1,\n"
    "            0, 12, p1, p1, p1, p1, p1,\n"
    "            13, 14, 15, p1, p1, p1, p1,\n"
    "            13, 20, 16, 17, p1, p1, p1,\n"
    "            18, 19, p1, p1, p1, p1, p1,\n"
    "            13, 20, 21, 22, 23, p1, p1,\n"
    "        ]\n"
    "        rW, rb = _build_ramp_matrix(10, specs)\n"
    "        self.register_buffer('ramp_W', rW)\n"
    "        self.register_buffer('ramp_b', rb)\n"
    "        self.register_buffer('prod_idx', torch.tensor(prod_idx, dtype=torch.long))\n\n"
    + fwd_src,
    ns,
)
SplayChampFusedV9 = ns["SplayChampFusedV9"]

if __name__ == "__main__":
    pol, _ = load_unified_policy(BASE / "outputs/unified-v9/phase5e/p5e_5_sb4/best.pt", device="cpu")
    mod = SplayChampFusedV9(pol.eval()).eval()
    dummy = torch.zeros(1, 1097)
    dummy[:, 978:984] = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    out_p = BASE / "outputs/unified-v9/exported_onnx/4A_unified_v9_splay_deepsquat30s_champ.onnx"
    torch.onnx.export(mod, dummy, str(out_p), input_names=["obs"], output_names=["target_pose"], opset_version=17, do_constant_folding=True, dynamo=False)
    m = onnx.load(str(out_p))
    onnx.checker.check_model(m)
    check_contract(m)
    print("Exported", out_p, out_p.stat().st_size)
