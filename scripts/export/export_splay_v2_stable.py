"""Reproducible Single-File ONNX Exporter for SplayV2StableFusedV9 (Phase 5F Anti-Fall + Anti-Chatter).

Upgrades over SplayChampFusedV9 (export_splay_champ_b3.py):
  1. Post-30s g_emerg_low hijack fix: g_emg_eff = g_emg * (1 - g_brk), so pre-30s side-roll rescue
     is 100% bit-identical while post-30s H3_raw has full authority to roll over and stand up!
  2. Anti-backtilt g_sq_v2 (G0 or G1): adds ramp(backtilt_hi - ego_fwd_z) to g_sq so H3_punch_net
     never triggers while tipping backward during 30s rise or low-crawler Dorsal Hammer swings.
  3. 100% pure CUDA-EP-native tensor ops (zero Atan/Einsum/ScatterND, <11 MB, ~7 ms idle-L40).
"""
import os
import argparse, sys
from pathlib import Path
import onnx, torch
import torch.nn.functional as F

BASE = Path(os.environ.get("HOLOBOXING_ROOT", str(Path(__file__).resolve().parents[2])))
sys.path[:0] = [str(BASE / "HoloMotion"), str(BASE / "scripts"), str(Path(__file__).resolve().parents[2] / "src" / "turtle_boxing" / "legacy"), str(Path(__file__).resolve().parents[2] / "src" / "turtle_boxing")]
from export_splay_champ_b3 import SplayChampFusedV9
from fast_fused_v9_export import _proj225_sqrt
from unified_policy import load_unified_policy
from holoboxing.evaluation.runtime.model_contract import check_contract


class SplayV2StableFusedV9(SplayChampFusedV9):
    def __init__(self, src, gate_mode: str = "G0"):
        super().__init__(src)
        assert gate_mode in ("G0", "G1", "BASE")
        self.gate_mode = gate_mode

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        B = obs.shape[0]
        z_obs = ((obs[:, :1095] - self.obs_mean) * self.obs_inv_std).clamp(-10.0, 10.0)

        h0 = F.elu((torch.matmul(z_obs, self.w0) + self.b0).reshape(B, 3, 512).transpose(0, 1))
        h1 = F.elu(torch.matmul(h0, self.w1) + self.b1)
        h2 = F.elu(torch.matmul(h1, self.w2) + self.b2)
        out3 = torch.matmul(h2, self.w3) + self.b3

        lat3 = out3[:, :, :32]
        lat3_u = lat3 / torch.sqrt((lat3 * lat3).sum(dim=-1, keepdim=True) + 1e-12)
        dh = F.elu(torch.matmul(lat3_u, self.dw0) + self.db0)
        dh = F.elu(torch.matmul(dh, self.dw1) + self.db1)
        dec3 = _proj225_sqrt(torch.matmul(dh, self.dw2) + self.db2, self.eps_ex, self.eps_ez)

        a3_all = torch.sigmoid(out3[:, :, 122:123]) * self.alpha_mask
        base3 = (1.0 - a3_all) * dec3 + a3_all * self.neutral_ref
        res3 = torch.tanh(out3[:, :, 32:122])
        delta3 = (
            (1.0 - self.tw) * (res3[:, :, :45] * self.scales_3).unsqueeze(2)
            + self.tw * (res3[:, :, 45:90] * self.scales_3).unsqueeze(2)
        ).reshape(3, B, 225)
        y3_raw = _proj225_sqrt(base3 + delta3, self.eps_ex, self.eps_ez)

        direct_39 = obs.index_select(1, self.idx_direct_39)
        rx = direct_39[:, 0:3]
        rz = direct_39[:, 3:6]
        ry = torch.stack(
            (rz[:, 1] * rx[:, 2] - rz[:, 2] * rx[:, 1],
             rz[:, 2] * rx[:, 0] - rz[:, 0] * rx[:, 2],
             rz[:, 0] * rx[:, 1] - rz[:, 1] * rx[:, 0]), dim=-1,
        )
        R_p2h = torch.stack((rx, ry, rz), dim=-1)
        R_h2p = R_p2h.transpose(-1, -2)

        pts_h = torch.matmul(obs.index_select(1, self.idx_14x3).reshape(B, 14, 3), R_h2p)
        op0 = pts_h[:, 0, :]
        dxy = torch.sqrt((op0[:, 0:1] * op0[:, 0:1] + op0[:, 1:2] * op0[:, 1:2]).clamp_min(1e-6))
        ux = op0[:, 0:1] / dxy
        uy = op0[:, 1:2] / dxy

        ego_pelv_h = -0.5 * (pts_h[:, 10, 2:3] + pts_h[:, 11, 2:3])
        ego_h = (ego_pelv_h + 0.04).clamp(0.0, 1.2)
        opp_dz = op0[:, 2:3]
        opp_z_est = (ego_h + opp_dz).clamp(0.0, 1.2)
        ego_up_z = rz[:, 2:3]
        ego_fwd_z = rx[:, 2:3]

        t_rem = obs[:, 1095:1096]
        w_clk = t_rem * self.freq_vec
        has_t = (t_rem.abs() > 1e-4).to(obs.dtype)
        clock = torch.stack((torch.sin(w_clk), torch.cos(w_clk)), dim=-1).reshape(B, 6) * has_t
        feat_93 = torch.cat(
            (
                pts_h[:, :12, :].reshape(B, 36),
                direct_39,
                (op0.unsqueeze(1) - pts_h[:, 12:14, :]).reshape(B, 6),
                dxy,
                ux,
                uy,
                ego_h,
                opp_z_est,
                ego_up_z.clamp(-1.0, 1.0),
                clock,
            ),
            dim=-1,
        )
        ph = F.elu(torch.matmul(feat_93, self.pw0) + self.pb0)
        ph = F.elu(torch.matmul(ph, self.pw1) + self.pb1)
        ph = F.elu(torch.matmul(ph, self.pw2) + self.pb2)
        a = torch.tanh(torch.matmul(ph, self.pw3) + self.pb3)

        b_all_h = torch.matmul(dec3[2].reshape(B, 75, 3), R_h2p).reshape(B, 5, 5, 9)
        cx_t = (1.0 - self.t_frac) + self.t_frac * ux
        sy_t = self.t_frac * uy
        cn = torch.sqrt((cx_t * cx_t + sy_t * sy_t).clamp_min(1e-6))
        cos_turn = cx_t / cn
        sin_turn = sy_t / cn

        ang = a.index_select(1, self.idx_ang3).unsqueeze(-1) * self.ang_scales
        c_ang, s_ang = torch.cos(ang), torch.sin(ang)
        cz = cos_turn * c_ang[:, 0] - sin_turn * s_ang[:, 0]
        sz = sin_turn * c_ang[:, 0] + cos_turn * s_ang[:, 0]
        cp, sp = c_ang[:, 1], s_ang[:, 1]
        cr, sr = c_ang[:, 2], s_ang[:, 2]

        R_body = torch.stack(
            (cz * cp, cz * sp * sr - sz * cr, cz * sp * cr + sz * sr,
             sz * cp, sz * sp * sr + cz * cr, sz * sp * cr - cz * sr,
             -sp, cp * sr, cp * cr), dim=-1,
        ).reshape(B, 5, 1, 3, 3)

        ref_all_h = torch.matmul(R_body, self.neutral_pts_xz).transpose(-1, -2).reshape(B, 5, 5, 9)
        w_pt = torch.sigmoid(a[:, 21:26] * 2.5).view(B, 1, 5, 1)
        mix_h = (1.0 - w_pt) * b_all_h + w_pt * ref_all_h

        mx = mix_h[..., 3:6] + self.eps_ex
        mz = mix_h[..., 6:9]
        mx_u = mx / torch.sqrt((mx * mx).sum(dim=-1, keepdim=True) + 1e-12)
        mz0 = mz - (mz * mx_u).sum(dim=-1, keepdim=True) * mx_u + self.eps_ez
        mz_u = mz0 / torch.sqrt((mz0 * mz0).sum(dim=-1, keepdim=True) + 1e-12)

        sh_local = torch.matmul(a, self.shift_W).reshape(B, 5, 5, 3) + self.shift_b
        ank_z = (-(a[:, 2:3] * 0.24 + self.pelvis_bias)).clamp_min(0.0) * self.ankle_lift_gain
        sh_local = sh_local + ank_z.view(B, 1, 1, 1) * self.ank_z_mask
        R_ul = torch.stack((ux, uy, -uy, ux), dim=-1).reshape(B, 2, 2)
        sh_xy = torch.matmul(sh_local[..., :2].reshape(B, 25, 2), R_ul).reshape(B, 5, 5, 2)
        pos_h_out = mix_h[..., :3] + torch.cat((sh_xy, sh_local[..., 2:3]), dim=-1)

        y3_punch = torch.matmul(torch.cat((pos_h_out, mx_u, mz_u), dim=-1).reshape(B, 75, 3), R_p2h).reshape(B, 225)

        sp_norm = torch.sqrt((rz[:, 0:1] * rz[:, 0:1] + rz[:, 1:2] * rz[:, 1:2]).clamp_min(1e-6))
        sx, sy = rz[:, 0:1] / sp_norm, rz[:, 1:2] / sp_norm
        along = op0[:, 0:1] * sx + op0[:, 1:2] * sy
        side = -op0[:, 0:1] * sy + op0[:, 1:2] * sx
        dx_seg = along - along.clamp(-0.12, 0.34)
        d_sp = torch.sqrt((dx_seg * dx_seg + side * side).clamp_min(1e-8))
        opa = opp_dz - 0.5 * (pts_h[:, 3, 2:3] + pts_h[:, 4, 2:3])

        g_in = torch.cat((ego_up_z, ego_pelv_h, ry[:, 2:3].abs(), dxy, opp_dz, opa, along, d_sp, t_rem, obs[:, 1096:1097]), dim=-1)
        ramps = (torch.matmul(g_in, self.ramp_W) + self.ramp_b).clamp(0.0, 1.0)
        ramps_pad = torch.cat((ramps, self.one_col.expand(B, 1)), dim=-1)
        prods = ramps_pad.index_select(1, self.prod_idx).reshape(B, 8, 7).prod(dim=-1)

        g_pin = torch.maximum(prods[:, 0:1], prods[:, 1:2])
        g_not_pin = ((0.15 - g_pin) / 0.12).clamp(0.0, 1.0)
        g_fin = g_not_pin * prods[:, 2:3]
        g_emg = prods[:, 3:4]
        g_brk = g_not_pin * torch.maximum(torch.maximum(prods[:, 4:5], prods[:, 5:6]), prods[:, 7:8])

        if self.gate_mode == "BASE":
            g_emg_eff = g_emg
            g_sq = prods[:, 6:7]
        elif self.gate_mode == "G0":
            g_emg_eff = g_emg * (1.0 - g_brk)
            g_sq = (
                ((ego_up_z - 0.62) / 0.14).clamp(0.0, 1.0)
                * ((ego_pelv_h - 0.16) / 0.12).clamp(0.0, 1.0)
                * ((0.28 - ego_fwd_z) / 0.16).clamp(0.0, 1.0)
            )
        elif self.gate_mode == "G1":
            g_emg_eff = g_emg * (1.0 - g_brk)
            g_sq = (
                ((ego_up_z - 0.58) / 0.14).clamp(0.0, 1.0)
                * ((ego_pelv_h - 0.14) / 0.14).clamp(0.0, 1.0)
                * ((0.34 - ego_fwd_z) / 0.16).clamp(0.0, 1.0)
            )

        w_esc = (g_pin + g_emg_eff - g_pin * g_emg_eff).clamp(0.0, 1.0)
        w_box = (1.0 - w_esc) * g_brk * (1.0 - 0.50 * g_fin * (1.0 - g_sq))
        w_low = (1.0 - w_esc - w_box).clamp(0.0, 1.0)
        w4 = torch.cat((w_low, w_esc, w_box * (1.0 - g_sq), w_box * g_sq), dim=-1)
        y4 = torch.cat((y3_raw, y3_punch.unsqueeze(0)), dim=0).transpose(0, 1)
        y_mix = torch.matmul(w4.unsqueeze(1), y4).squeeze(1)
        return _proj225_sqrt(y_mix, self.eps_ex, self.eps_ez)


def export_one(ckpt: Path, gate_mode: str, out_path: Path):
    pol, _ = load_unified_policy(ckpt, device="cpu")
    mod = SplayV2StableFusedV9(pol.eval(), gate_mode=gate_mode).eval()
    dummy = torch.zeros(1, 1097)
    dummy[:, 978:984] = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        mod, dummy, str(out_path),
        input_names=["obs"], output_names=["target_pose"],
        opset_version=17, do_constant_folding=True, dynamo=False,
    )
    m = onnx.load(str(out_path))
    onnx.checker.check_model(m)
    check_contract(m)
    ops = {n.op_type for n in m.graph.node}
    bad = ops & {"Atan", "Einsum", "ScatterND"}
    assert not bad, f"Forbidden ops: {bad}"
    print(f"EXPORTED {out_path.name} ({out_path.stat().st_size} bytes, {len(m.graph.node)} nodes, mode={gate_mode})", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--gate-mode", type=str, default="G0")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    export_one(args.ckpt, args.gate_mode, args.out)
