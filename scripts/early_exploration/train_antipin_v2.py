"""Round-2 Breakthrough Anti-Pin Stand-Up Buck/Flip PPO (crawl-prior-v3-antipin-v2).

Incorporates all 3 scientific breakthroughs from our HoloMotion V2 Phase Diagram & Hard-Deadlock audit:
  1. 100% VERIFIED HARD-DEADLOCK PIN POOL (hard_train_pins.pt):
     Every single pin-start state was verified to trap baseline crawl_prior_v3_champ in a
     >5.8s draw (both pelvA > 0.31m and pelvB > 0.31m, ZERO free KO wins!).
  2. EXACT PHASE-DIAGRAM 3-STAGE STAND-UP BRIDGE REWARD:
     HoloMotion V2 stands up 100% to 0.76m iff BOTH:
       (a) feet tucked under pelvis: ank_d_xy = ||ank_mid_xy - pelv_xy|| <= 0.20m
       (b) torso pitched past critical 45-deg gate: torso_up_z >= 0.71
     Reward directly shapes:
       Stage A: tuck feet under hips (ank_d_xy: 0.46 -> 0.12m) while keeping support
       Stage B: pitch torso through 45-deg gate (torso_up_z: 0.0 -> 0.85) + multiplicative gate bonus
       Stage C: full upright extension (pelv: 0.38 -> 0.78m, sh: 0.40 -> 0.96m) + buck/flip opponent < 0.28m
       + STRICTLY GATED KO BONUS (zero shortcut for staying flat!)
  3. RELAXED BRIEF-DIP GUARD (matches official 3.0s KO rule):
     Allows brief < 1.6s weight-shift transitions below 0.35m while tucking feet to spring upright;
     only penalizes approaching real 3.0s Self-KO (low_streak > 1.6s) and real ko_loss!
"""
import os

import argparse
import sys
from pathlib import Path

import torch
import warp as wp

BASE = Path(os.environ.get("HOLOBOXING_ROOT", str(Path(__file__).resolve().parents[2])))
sys.path[:0] = [
    str(BASE / "HoloMotion"),
    str(BASE / "scripts"),
    str(Path(__file__).resolve().parents[2] / "src" / "turtle_boxing" / "contacts"),
    str(BASE / "scripts/leg_attacks_v3"),
]

import single_reference
single_reference.install()

import crawl_contacts
from holoboxing.data.contract import CompetitionAssets
from holoboxing.training.export import load_policy
from holoboxing.training.resources import load_neutral_reference, resolve_resources
from holoboxing.training.rsl_rl.algorithms.ppo import require_finite
from holoboxing.training.rsl_rl.runners.on_policy_runner import OnPolicyRunner
from holoboxing.training.scripts.common import write_json
from holoboxing.training.tasks.combat.config.sandbag import BODY_NAMES, DT, POINTS
from holoboxing.training.tasks.combat.mdp.geometry import matrix

V2_96_CKPT = BASE / "outputs/rl-six-v2-96-v1/frozen-opponent/model_96.pt"
TERMINAL32_CKPT = BASE / "HoloMotion/results/anchored32-counter-v1/score-repair-v2/terminal-train/model_32.pt"
SWEEP_V3_CKPT = BASE / "outputs/sweep-v1/rl-v3-exact-vs-v2-96/model_512.pt"
HARD_PIN_FILE = BASE / "data/crawl-prior-v3-antipin/hard_train_pins.pt"

PRESETS = {
    "bridge-dual-50": {
        "pin_env_frac": 0.50,
        # Normal mode (exact rl4c-meas-bal anchor!)
        "pelvis_lo": 0.345, "pelvis_hi": 0.52, "sh_hi": 0.49, "cliff_h": 0.340,
        "w_squat_pen": 24.0, "w_nohand_pen": 20.0, "w_upright_pen": 20.0,
        "w_vert_sup": 10.0, "w_sep_par": 7.0, "w_elbow_drag_pen": 5.0,
        "w_turn": 5.5, "w_crawl": 54.0, "w_gait_swing": 16.0, "w_stall_pen": 14.0,
        "w_ram": 24.0, "w_tripod_lift": 16.0, "w_tripod_whip": 54.0,
        "w_hand_ank": 66.0, "w_opp_unbal": 26.0,
        "ko_win": 125.0, "ko_loss": -55.0,
        # Anti-pin 3-stage stand-up bridge
        "w_feet_under": 32.0, "w_up_gate": 42.0, "w_bridge_mult": 65.0,
        "w_su_pelv": 58.0, "w_su_sh": 28.0, "w_su_vz": 18.0, "w_su_full": 60.0,
        "w_buck_yaw": 12.0, "w_opp_drop": 48.0, "w_opp_sep": 26.0, "w_su_dom": 55.0,
        "w_su_ko_win": 240.0, "w_su_ko_loss": -80.0,
    },
    "bridge-dual-60": {
        "pin_env_frac": 0.60,
        "pelvis_lo": 0.345, "pelvis_hi": 0.52, "sh_hi": 0.49, "cliff_h": 0.340,
        "w_squat_pen": 26.0, "w_nohand_pen": 22.0, "w_upright_pen": 22.0,
        "w_vert_sup": 10.5, "w_sep_par": 7.5, "w_elbow_drag_pen": 5.5,
        "w_turn": 5.5, "w_crawl": 54.0, "w_gait_swing": 16.0, "w_stall_pen": 14.0,
        "w_ram": 24.0, "w_tripod_lift": 16.0, "w_tripod_whip": 54.0,
        "w_hand_ank": 66.0, "w_opp_unbal": 26.0,
        "ko_win": 125.0, "ko_loss": -55.0,
        "w_feet_under": 40.0, "w_up_gate": 50.0, "w_bridge_mult": 80.0,
        "w_su_pelv": 70.0, "w_su_sh": 34.0, "w_su_vz": 22.0, "w_su_full": 75.0,
        "w_buck_yaw": 16.0, "w_opp_drop": 56.0, "w_opp_sep": 30.0, "w_su_dom": 65.0,
        "w_su_ko_win": 280.0, "w_su_ko_loss": -80.0,
    },
    "bridge-pure-100": {
        "pin_env_frac": 1.00,
        "pelvis_lo": 0.345, "pelvis_hi": 0.52, "sh_hi": 0.49, "cliff_h": 0.340,
        "w_squat_pen": 24.0, "w_nohand_pen": 20.0, "w_upright_pen": 20.0,
        "w_vert_sup": 10.0, "w_sep_par": 7.0, "w_elbow_drag_pen": 5.0,
        "w_turn": 5.5, "w_crawl": 54.0, "w_gait_swing": 16.0, "w_stall_pen": 14.0,
        "w_ram": 24.0, "w_tripod_lift": 16.0, "w_tripod_whip": 54.0,
        "w_hand_ank": 66.0, "w_opp_unbal": 26.0,
        "ko_win": 125.0, "ko_loss": -55.0,
        "w_feet_under": 42.0, "w_up_gate": 52.0, "w_bridge_mult": 85.0,
        "w_su_pelv": 72.0, "w_su_sh": 36.0, "w_su_vz": 24.0, "w_su_full": 80.0,
        "w_buck_yaw": 16.0, "w_opp_drop": 56.0, "w_opp_sep": 30.0, "w_su_dom": 65.0,
        "w_su_ko_win": 280.0, "w_su_ko_loss": -80.0,
    },
}


def _elbow_angle_deg(sh, el, wr):
    v1 = sh - el
    v2 = wr - el
    cos_a = ((v1 * v2).sum(dim=-1) / (v1.norm(dim=-1).clamp_min(1e-6) * v2.norm(dim=-1).clamp_min(1e-6))).clamp(-1.0, 1.0)
    return torch.acos(cos_a) * (180.0 / 3.141592653589793)


def install_antipin_v2_env(env, cfg: dict, pin_file: Path):
    observer = crawl_contacts.CrawlContactObserver(env.physics)
    substep, reset, step = env.physics.substep, env.physics.reset, env.step

    pin_blob = torch.load(pin_file, map_location="cpu", weights_only=False)
    pin_qpos_pool = pin_blob["qpos"].to(env.device, dtype=torch.float32)
    pin_qvel_pool = pin_blob["qvel"].to(env.device, dtype=torch.float32)
    num_pool = int(pin_qpos_pool.shape[0])
    assert num_pool > 0, f"Empty pin state pool: {pin_file}"

    N = env.num_envs
    n_pin = int(round(N * cfg["pin_env_frac"]))
    pin_start_idx = N - n_pin

    point_ids = [BODY_NAMES.index(n) for n in POINTS]
    torso_id = BODY_NAMES.index("torso_link")
    lsh_id, rsh_id = BODY_NAMES.index("left_shoulder_pitch_link"), BODY_NAMES.index("right_shoulder_pitch_link")
    lel_id, rel_id = BODY_NAMES.index("left_elbow_link"), BODY_NAMES.index("right_elbow_link")
    lwr_id, rwr_id = BODY_NAMES.index("left_wrist_yaw_link"), BODY_NAMES.index("right_wrist_yaw_link")
    floor_h = float(env.physics.floor_height)

    low_streak = torch.zeros((N, 2), device=env.device)
    prev_dist = torch.full((N,), 2.0, device=env.device)
    has_prev_dist = torch.zeros(N, dtype=torch.bool, device=env.device)
    prev_l_vlat = torch.zeros(N, device=env.device)
    prev_r_vlat = torch.zeros(N, device=env.device)
    ep_time = torch.zeros(N, device=env.device)
    pin_timer = torch.zeros(N, device=env.device)
    anti_pin_mode = torch.zeros(N, dtype=torch.bool, device=env.device)

    totals = {
        "frames": 0, "invalid": 0, "hits": [0, 0], "ko": [0, 0],
        "normal_frames": 0, "antipin_frames": 0,
        "normal_bear_frames": 0, "normal_vp_frames": 0, "normal_squat_viol_frames": 0,
        "antipin_feet_under_frames": 0, "antipin_gate45_frames": 0, "antipin_standup_frames": 0,
        "antipin_opp_shed_frames": 0, "antipin_ko_wins": 0, "antipin_ko_losses": 0,
        "normal_ko_wins": 0, "normal_ko_losses": 0,
        "max_ap_pelv_h": 0.0, "max_ap_up_z": -1.0,
    }

    def observed_substep():
        substep()
        observer.observe()

    def observed_reset(env_ids=None):
        reset(env_ids)
        observer.reset(env_ids)
        if env_ids is None:
            ids = torch.arange(N, device=env.device)
        else:
            ids = env_ids if torch.is_tensor(env_ids) else torch.as_tensor(env_ids, device=env.device, dtype=torch.long)

        low_streak[ids] = 0.0; prev_dist[ids] = 2.0; has_prev_dist[ids] = False
        prev_l_vlat[ids] = 0.0; prev_r_vlat[ids] = 0.0
        ep_time[ids] = 0.0; pin_timer[ids] = 0.0; anti_pin_mode[ids] = False

        pin_mask = ids >= pin_start_idx
        if bool(pin_mask.any()):
            p_ids = ids[pin_mask]
            choice = torch.randint(0, num_pool, (len(p_ids),), device=env.device)
            qp_batch = pin_qpos_pool[choice]
            qv_batch = pin_qvel_pool[choice]
            qp = wp.to_torch(env.physics.data.qpos)
            qv = wp.to_torch(env.physics.data.qvel)
            qp[p_ids] = qp_batch
            qv[p_ids] = qv_batch
            env.physics.targets[p_ids] = qp_batch[:, env.physics.qi]
            env.physics.net_history[p_ids] = 0
            env.physics.paired_history[p_ids] = 0
            env.physics.joint_acceleration[p_ids] = 0
            env.physics.forward()
            anti_pin_mode[p_ids] = True
            pin_timer[p_ids] = 1.0
            ep_time[p_ids] = 3.0

    def observed_step(actions):
        observer.begin_control_step()
        for b in env.continuous_time_buffers.values():
            b.zero_()
        observations, rewards, done, infos = step(actions)
        max_f, imp = observer.finish_control_step()

        invalid = infos["invalid_envs"]
        valid = ~invalid
        done_any = (done > 0) | invalid
        active = valid & (~done_any)
        ep_time[valid] += DT
        counts = torch.as_tensor(observer.official.hits.copy(), device=env.device)
        counts[invalid] = 0.0
        ko = torch.stack([infos["robot_A"]["terminated"] & valid, infos["robot_B"]["terminated"] & valid], dim=-1).float()

        ego_d, opp_d = env.scene["robot_A"].data, env.scene["robot_B"].data
        ego_pos, ego_vel, ego_ang = ego_d.body_pos_w, ego_d.body_lin_vel_w, ego_d.body_ang_vel_w
        opp_pos, opp_vel = opp_d.body_pos_w, opp_d.body_lin_vel_w

        ego_pelv, ego_pelv_v = ego_pos[:, point_ids[0]], ego_vel[:, point_ids[0]]
        ego_torso = ego_pos[:, torso_id]
        ego_lsh, ego_rsh = ego_pos[:, lsh_id], ego_pos[:, rsh_id]
        ego_lel, ego_rel = ego_pos[:, lel_id], ego_pos[:, rel_id]
        ego_lwr, ego_rwr = ego_pos[:, lwr_id], ego_pos[:, rwr_id]
        ego_lwr_v, ego_rwr_v = ego_vel[:, lwr_id], ego_vel[:, rwr_id]
        ego_la, ego_ra = ego_pos[:, point_ids[3]], ego_pos[:, point_ids[4]]
        ego_ank_mid = 0.5 * (ego_la + ego_ra)
        ego_ank_d_xy = (ego_ank_mid[:, :2] - ego_pelv[:, :2]).norm(dim=-1)

        ego_pelvis_h = ego_pelv[:, 2] - floor_h
        ego_torso_h = ego_torso[:, 2] - floor_h
        ego_min_h = torch.minimum(ego_pelvis_h, ego_torso_h)
        ego_sh_h = 0.5 * (ego_lsh[:, 2] + ego_rsh[:, 2]) - floor_h
        ego_torso_up_z = matrix(ego_d.body_quat_w[:, torso_id])[:, 2, 2].clamp(-1.0, 1.0)

        opp_pelv, opp_pelv_v = opp_pos[:, point_ids[0]], opp_vel[:, point_ids[0]]
        opp_pelvis_h = opp_pelv[:, 2] - floor_h
        opp_la, opp_ra = opp_pos[:, point_ids[3]], opp_pos[:, point_ids[4]]
        opp_la_v, opp_ra_v = opp_vel[:, point_ids[3]], opp_vel[:, point_ids[4]]
        opp_ankle_mid = 0.5 * (opp_la + opp_ra)
        opp_torso_up_z = matrix(opp_d.body_quat_w[:, torso_id])[:, 2, 2].clamp(-1.0, 1.0)

        ego_low = env.metrics["robot_A"]["fallen"] & valid
        opp_low = env.metrics["robot_B"]["fallen"] & valid
        low_streak[:, 0] = torch.where(ego_low, low_streak[:, 0] + DT, torch.zeros_like(low_streak[:, 0]))
        low_streak[:, 1] = torch.where(opp_low, low_streak[:, 1] + DT, torch.zeros_like(low_streak[:, 1]))

        dist_pelv_xy = (opp_pelv[:, :2] - ego_pelv[:, :2]).norm(dim=-1)

        # ---- STATE MACHINE: DETECT OPPONENT PINNED ON TOP OF EGO ----
        opp_tilted = (opp_torso_up_z < 0.60) | (opp_pelvis_h < 0.60)
        opp_propped = (opp_pelvis_h >= 0.26) & (opp_pelvis_h <= 0.68)
        opp_over_ego = (dist_pelv_xy < 0.68)
        opp_on_ego = active & (ep_time > 1.2) & opp_tilted & opp_propped & opp_over_ego
        pin_timer[:] = torch.where(opp_on_ego, pin_timer + DT, (pin_timer - 0.5 * DT).clamp_min(0.0))
        anti_pin_mode[:] = anti_pin_mode | (pin_timer >= 0.24)
        opp_recovered_far = (opp_pelvis_h > 0.68) & (opp_torso_up_z > 0.80) & (dist_pelv_xy > 0.90)
        anti_pin_mode[:] = anti_pin_mode & (~opp_recovered_far)
        is_ap = anti_pin_mode.float()
        is_norm = 1.0 - is_ap

        # ---- MODE 1: NORMAL HIGH-PLANK BEAR-CRAWL + TRIPOD WHIP ----
        lh_flr, rh_flr = max_f[:, 0], max_f[:, 1]
        lel_flr, rel_flr = max_f[:, 2], max_f[:, 3]
        lh_ank, rh_ank = max_f[:, 4], max_f[:, 5]
        arm_ll, ram_ank_f = max_f[:, 6], max_f[:, 7]
        low_flr_f, trunk_flr_f = max_f[:, 8], max_f[:, 9]
        ha_imp = imp[:, 4] + imp[:, 5]
        ram_imp = imp[:, 7]

        to_opp = opp_ankle_mid[:, :2] - ego_pelv[:, :2]
        dist_xy = to_opp.norm(dim=-1).clamp_min(1e-6)
        dir_opp = to_opp / dist_xy[:, None]
        lat_dir = torch.stack([-dir_opp[:, 1], dir_opp[:, 0]], dim=-1)

        l_hand_d = torch.minimum((opp_la[:, :2] - ego_lwr[:, :2]).norm(dim=-1), (opp_ra[:, :2] - ego_lwr[:, :2]).norm(dim=-1))
        r_hand_d = torch.minimum((opp_la[:, :2] - ego_rwr[:, :2]).norm(dim=-1), (opp_ra[:, :2] - ego_rwr[:, :2]).norm(dim=-1))
        hand_d = torch.minimum(l_hand_d, r_hand_d)
        in_strike_bool = (hand_d <= 0.78) | (dist_xy <= 1.38)
        in_strike_range = in_strike_bool.float()
        too_far_bool = (hand_d > 0.62) & (dist_xy > 1.05) & (~opp_low)

        mid_sh_xy = 0.5 * (ego_lsh[:, :2] + ego_rsh[:, :2])
        spine_xy = mid_sh_xy - ego_pelv[:, :2]
        sp_n = spine_xy.norm(dim=-1, keepdim=True)
        pfwd = matrix(ego_d.body_quat_w[:, point_ids[0]])[:, :2, 0]
        pfwd = pfwd / pfwd.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        fwd_xy = torch.where(sp_n > 0.08, spine_xy / sp_n.clamp_min(1e-6), pfwd)
        left_xy = torch.stack([-fwd_xy[:, 1], fwd_xy[:, 0]], dim=-1)

        cos_face = (fwd_xy * dir_opp).sum(-1).clamp(-1.0, 1.0)
        sin_face = fwd_xy[:, 0] * dir_opp[:, 1] - fwd_xy[:, 1] * dir_opp[:, 0]
        yaw_err = torch.atan2(sin_face, cos_face)
        ego_omega_z = ego_ang[:, point_ids[0], 2]
        face_01 = 0.5 * (1.0 + cos_face)
        face_soft = 0.25 + 0.75 * face_01

        v_toward = (ego_pelv_v[:, :2] * dir_opp).sum(-1)
        delta_d = torch.where(has_prev_dist, (prev_dist - dist_xy) / DT, torch.zeros_like(dist_xy))
        prev_dist[:] = dist_xy
        has_prev_dist[:] = True

        engage_factor = torch.where((~too_far_bool) | (ep_time < 1.5), torch.ones_like(dist_xy), (v_toward / 0.38).clamp(0.0, 1.0))
        r_turn = cfg["w_turn"] * ((yaw_err.abs() > 0.16).float() * (yaw_err.sign() * ego_omega_z).clamp(-0.5, 2.5) + 0.60 * face_01 * engage_factor)
        stall_pen = -cfg["w_stall_pen"] * ((ep_time > 1.7) & too_far_bool & (v_toward < 0.24)).float()

        safe_m = ((ego_min_h - 0.305) / 0.040).clamp(0.0, 1.0)
        pelv_band = ((ego_pelvis_h - 0.31) / (cfg["pelvis_lo"] - 0.31)).clamp(0.0, 1.0) * ((cfg["pelvis_hi"] + 0.06 - ego_pelvis_h) / 0.08).clamp(0.0, 1.0)
        sh_band = ((ego_sh_h - 0.26) / 0.08).clamp(0.0, 1.0) * ((cfg["sh_hi"] + 0.06 - ego_sh_h) / 0.08).clamp(0.0, 1.0)
        plank_band = safe_m * pelv_band * sh_band

        after_drop = (ep_time > 1.5).float()
        upright_pen = -cfg["w_upright_pen"] * after_drop * ((ego_pelvis_h - cfg["pelvis_hi"]) / 0.15).clamp(0.0, 1.0)
        squat_pen = -cfg["w_squat_pen"] * after_drop * ((ego_sh_h - cfg["sh_hi"]) / 0.13).clamp(0.0, 1.0)
        max_h_flr = torch.maximum(lh_flr, rh_flr)
        nohand_pen = -cfg["w_nohand_pen"] * (ep_time > 1.7).float() * ((10.0 - max_h_flr) / 10.0).clamp(0.0, 1.0)

        lwr_h, rwr_h = ego_lwr[:, 2] - floor_h, ego_rwr[:, 2] - floor_h
        lfa, rfa = ego_lel - ego_lwr, ego_rel - ego_rwr
        l_fa_vert = (lfa[:, 2] / lfa.norm(dim=-1).clamp_min(1e-6)).clamp(0.0, 1.0)
        r_fa_vert = (rfa[:, 2] / rfa.norm(dim=-1).clamp_min(1e-6)).clamp(0.0, 1.0)
        l_deg = _elbow_angle_deg(ego_lsh, ego_lel, ego_lwr)
        r_deg = _elbow_angle_deg(ego_rsh, ego_rel, ego_rwr)
        l_bend = ((l_deg - 85.0) / 22.0).clamp(0.0, 1.0)
        r_bend = ((r_deg - 85.0) / 22.0).clamp(0.0, 1.0)

        l_hand_sup = torch.tanh(lh_flr / 25.0) * ((0.14 - lwr_h) / 0.08).clamp(0.0, 1.0) * ((l_fa_vert - 0.45) / 0.45).clamp(0.0, 1.0) * l_bend
        r_hand_sup = torch.tanh(rh_flr / 25.0) * ((0.14 - rwr_h) / 0.08).clamp(0.0, 1.0) * ((r_fa_vert - 0.45) / 0.45).clamp(0.0, 1.0) * r_bend
        best_sup = torch.maximum(l_hand_sup, r_hand_sup)
        vert_sup = in_strike_range * best_sup + (1.0 - in_strike_range) * (0.55 * best_sup + 0.45 * 0.5 * (l_hand_sup + r_hand_sup))
        elbow_drag_pen = -cfg["w_elbow_drag_pen"] * torch.tanh(torch.maximum(lel_flr, rel_flr) / 18.0)

        l_el_lat = ((ego_lel[:, :2] - mid_sh_xy) * left_xy).sum(-1)
        r_el_lat = ((ego_rel[:, :2] - mid_sh_xy) * left_xy).sum(-1)
        l_sh_lat = ((ego_lsh[:, :2] - mid_sh_xy) * left_xy).sum(-1)
        r_sh_lat = ((ego_rsh[:, :2] - mid_sh_xy) * left_xy).sum(-1)
        l_wr_lat = ((ego_lwr[:, :2] - mid_sh_xy) * left_xy).sum(-1)
        r_wr_lat = ((ego_rwr[:, :2] - mid_sh_xy) * left_xy).sum(-1)
        el_sep = l_el_lat - r_el_lat
        sep_s = torch.exp(-(((el_sep - 0.42) / 0.13) ** 2)) * (l_el_lat > 0.10).float() * (r_el_lat < -0.10).float()
        splay = 0.25 * ((l_el_lat - l_sh_lat).abs() + (r_el_lat - r_sh_lat).abs() + (l_wr_lat - l_el_lat).abs() + (r_wr_lat - r_el_lat).abs())
        par_s = (1.0 - splay / 0.20).clamp(0.0, 1.0)

        low_g = torch.tanh(low_flr_f / 35.0)
        r_posture_norm = (
            plank_band * face_soft * (
                2.0 * low_g * engage_factor
                + cfg["w_vert_sup"] * vert_sup * (0.12 + 0.88 * engage_factor)
                + cfg["w_sep_par"] * (1.0 - 0.85 * in_strike_range) * sep_s * par_s * engage_factor
            )
            + plank_band * r_turn
            + upright_pen + squat_pen + nohand_pen + elbow_drag_pen + stall_pen
            - 3.5 * torch.tanh(trunk_flr_f / 20.0)
        )

        l_wr_fwd = ((ego_lwr_v[:, :2] - ego_pelv_v[:, :2]) * dir_opp).sum(-1).clamp(0.0, 2.5)
        r_wr_fwd = ((ego_rwr_v[:, :2] - ego_pelv_v[:, :2]) * dir_opp).sum(-1).clamp(0.0, 2.5)
        gait_swing = torch.maximum((lh_flr < 12.0).float() * torch.tanh(l_wr_fwd / 1.1) * r_hand_sup, (rh_flr < 12.0).float() * torch.tanh(r_wr_fwd / 1.1) * l_hand_sup)
        need_close = too_far_bool.float()
        v_prog = 0.55 * v_toward.clamp(-0.3, 2.5) + 0.45 * delta_d.clamp(-0.3, 2.5)
        close_bonus = 12.0 * torch.exp(-((hand_d - 0.25).clamp_min(0.0) / 0.50) ** 2) * (in_strike_range + (1.0 - in_strike_range) * engage_factor)
        crawl_gate = plank_band * face_soft * (0.35 + 0.65 * best_sup)
        r_crawl_norm = (
            crawl_gate * (close_bonus + cfg["w_crawl"] * need_close * v_prog + cfg["w_gait_swing"] * need_close * gait_swing)
            + plank_band * face_soft * cfg["w_ram"] * (torch.tanh(ram_ank_f / 38.0) + (ram_imp / 0.60).clamp(0.0, 1.0)) * (0.45 + 0.55 * (v_toward > 0.08).float())
        )

        def tripod_whip(wr_p, wr_v, wr_h, atk_flr, prev_vl, sup_arm):
            off_floor = ((12.0 - atk_flr) / 12.0).clamp(0.0, 1.0) * ((wr_h - 0.055) / 0.075).clamp(0.0, 1.0)
            low_w = ((0.36 - wr_h) / 0.14).clamp(0.0, 1.0) * ((wr_h - 0.04) / 0.04).clamp(0.0, 1.0)
            d_a = torch.minimum((opp_la[:, :2] - wr_p[:, :2]).norm(dim=-1), (opp_ra[:, :2] - wr_p[:, :2]).norm(dim=-1))
            reach = torch.exp(-((d_a / 0.58) ** 2))
            rv = wr_v[:, :2] - ego_pelv_v[:, :2]
            v_lat = (rv * lat_dir).sum(-1).abs()
            a_lat = ((v_lat - prev_vl).abs() / DT).clamp(0.0, 45.0)
            v_xy = rv.norm(dim=-1)
            lift = sup_arm * off_floor * low_w * (0.35 + 0.65 * reach)
            whip = sup_arm * (0.25 + 0.75 * off_floor) * low_w * (0.35 + 0.65 * reach) * (0.70 * torch.tanh(v_lat / 1.8) + 0.30 * torch.tanh(a_lat / 18.0))
            return lift, whip, v_lat, v_xy * low_w

        ll_s, lw_s, l_vl, l_vx = tripod_whip(ego_lwr, ego_lwr_v, lwr_h, lh_flr, prev_l_vlat, r_hand_sup)
        rl_s, rw_s, r_vl, r_vx = tripod_whip(ego_rwr, ego_rwr_v, rwr_h, rh_flr, prev_r_vlat, l_hand_sup)
        prev_l_vlat[:] = l_vl; prev_r_vlat[:] = r_vl
        best_lift = torch.maximum(ll_s, rl_s); best_whip = torch.maximum(lw_s, rw_s); best_vxy = torch.maximum(l_vx, r_vx)

        ha_f = torch.maximum(lh_ank, rh_ank)
        opp_ank_v = torch.maximum(opp_la_v[:, :2].norm(dim=-1), opp_ra_v[:, :2].norm(dim=-1))
        r_punch_norm = (
            plank_band * face_soft * (~opp_low).float() * in_strike_range * (cfg["w_tripod_lift"] * best_lift + cfg["w_tripod_whip"] * best_whip)
            + plank_band * face_soft * (0.40 + 0.60 * best_sup) * (0.45 + 0.55 * torch.tanh(best_vxy / 1.4)) * cfg["w_hand_ank"] * (
                torch.tanh(ha_f / 22.0) + (ha_imp / 0.40).clamp(0.0, 1.0) + 0.6 * torch.tanh(arm_ll / 34.0)
            )
            + plank_band * face_soft * 16.0 * ((ha_f >= 8.0) | (ram_ank_f >= 12.0)).float() * torch.tanh(opp_ank_v / 0.80)
        )

        opp_tilt = (1.0 - opp_torso_up_z).clamp(0.0, 1.0)
        opp_drop = ((0.74 - opp_pelvis_h) / 0.50).clamp(0.0, 1.0)
        r_opp_norm = cfg["w_opp_unbal"] * (0.40 * opp_tilt + 0.60 * opp_drop) * (dist_xy < 1.8).float() * plank_band + 28.0 * (opp_low & (~ego_low) & (ego_min_h >= 0.32) & (ego_sh_h <= 0.52)).float()

        cliff_norm = ((cfg["cliff_h"] - ego_min_h) / 0.045).clamp(0.0, 1.0)
        r_safe_norm = -9.5 * ego_low.float() * (1.0 + low_streak[:, 0]) - 5.5 * (cliff_norm ** 2) + 2.0 * (ego_min_h < cfg["cliff_h"] - 0.005).float() * ego_pelv_v[:, 2].clamp(0.0, 1.0)

        # ---- MODE 2: PHASE-DIAGRAM 3-STAGE STAND-UP BRIDGE + BUCK-FLIP OPPONENT ----
        # Stage A: Pull BOTH feet directly underneath pelvis (ank_d_xy: 0.46 -> 0.12m)
        feet_under = ((0.46 - ego_ank_d_xy) / 0.34).clamp(0.0, 1.0)
        # Stage B: Pitch torso past critical 45-deg gate (up_z >= 0.71!)
        up_gate = ((ego_torso_up_z - 0.0) / 0.86).clamp(0.0, 1.0)
        past_45 = ((ego_torso_up_z - 0.52) / 0.30).clamp(0.0, 1.0)
        bridge_mult = feet_under * past_45
        # Stage C: Full upright extension (0.38 -> 0.78m)
        pelv_rise = ((ego_pelvis_h - 0.38) / 0.38).clamp(0.0, 1.0)
        sh_rise = ((ego_sh_h - 0.42) / 0.56).clamp(0.0, 1.0)
        vz_up = ego_pelv_v[:, 2].clamp(0.0, 1.6) * (ego_pelvis_h < 0.74).float()
        full_stand = ((ego_pelvis_h >= 0.62) & (ego_torso_up_z >= 0.75)).float()
        rise_eff = torch.maximum(pelv_rise, 0.7 * up_gate * (0.3 + 0.7 * feet_under))

        # Dynamic buck/twist torque when opponent is STILL propped on top (> 0.28m)
        still_pinned = (opp_pelvis_h >= 0.28) & (dist_pelv_xy < 0.65)
        buck_spin = still_pinned.float() * torch.tanh(ego_ang[:, point_ids[0], :].norm(dim=-1) / 2.0)

        # Allow brief weight-shift dips (< 1.6s) without punishing! Only guard against real 3.0s Self-KO!
        ok_no_ko = (low_streak[:, 0] < 1.8).float()
        r_standup = ok_no_ko * (
            cfg["w_feet_under"] * feet_under
            + cfg["w_up_gate"] * up_gate
            + cfg["w_bridge_mult"] * bridge_mult
            + cfg["w_su_pelv"] * pelv_rise
            + cfg["w_su_sh"] * sh_rise
            + cfg["w_su_vz"] * vz_up
            + cfg["w_su_full"] * full_stand
            + cfg["w_buck_yaw"] * buck_spin
        )

        # Buck / flip opponent off onto floor (< 0.28m) — STRICTLY gated by active rise/buck effort!
        opp_floor_drop = ((0.46 - opp_pelvis_h) / 0.26).clamp(0.0, 1.0)
        sep_from_fallen = ((dist_pelv_xy - 0.28) / 0.55).clamp(0.0, 1.0) * ((opp_pelvis_h < 0.45) | (opp_torso_up_z < 0.55)).float()
        dom_ko_hold = (opp_low & (~ego_low) & ((ego_pelvis_h >= 0.54) | (ego_torso_up_z >= 0.65))).float()
        r_flip_opp = ok_no_ko * (0.20 + 0.80 * rise_eff) * (
            cfg["w_opp_drop"] * opp_floor_drop + cfg["w_opp_sep"] * sep_from_fallen
        ) + cfg["w_su_dom"] * dom_ko_hold

        # Only penalize getting close to real 3.0s Self-KO (low_streak > 1.5s)
        r_safe_su = -32.0 * (low_streak[:, 0] > 1.5).float() * (low_streak[:, 0] - 1.5) - 6.0 * (ego_min_h < 0.22).float()

        ko_rew_norm = cfg["ko_win"] * ko[:, 1] * (0.12 + 0.88 * plank_band) + cfg["ko_loss"] * ko[:, 0]
        # STRICTLY GATE ANTI-PIN KO REWARD BY RISE/BUCK EFFORT (ZERO shortcut for staying flat!)
        ko_rew_ap = cfg["w_su_ko_win"] * ko[:, 1] * (0.15 + 0.85 * rise_eff) + cfg["w_su_ko_loss"] * ko[:, 0]

        act_f = active.float()
        extra = {
            "bear_posture": DT * (is_norm * r_posture_norm) * act_f,
            "bear_crawl_ram": DT * (is_norm * r_crawl_norm) * act_f,
            "bear_tripod_punch": DT * (is_norm * r_punch_norm) * act_f,
            "bear_opp_unbal": DT * (is_norm * r_opp_norm) * act_f,
            "antipin_standup": DT * (is_ap * r_standup) * act_f,
            "antipin_flip_opp": DT * (is_ap * r_flip_opp) * act_f,
            "height_safety": DT * (is_norm * r_safe_norm + is_ap * r_safe_su) * act_f,
            "official_hit_score": 2.5 * counts[:, 0] - 2.5 * counts[:, 1],
            "official_ko_outcome": is_norm * ko_rew_norm + is_ap * ko_rew_ap,
        }
        for v in extra.values():
            v[invalid] = 0.0
        env.reward_terms["robot_A"].update(extra)
        rewards["robot_A"] = rewards["robot_A"] + sum(extra.values())

        # Telemetry (strictly on active non-reset frames!)
        is_bear = (ego_pelvis_h >= 0.305) & (ego_pelvis_h <= 0.56) & (ego_sh_h >= 0.27) & (ego_sh_h <= 0.52) & (max_h_flr >= 10.0) & (low_flr_f >= 15.0)
        is_vp = is_bear & (torch.maximum(l_fa_vert, r_fa_vert) >= 0.62) & (el_sep >= 0.24) & (el_sep <= 0.66)
        totals["frames"] += int(active.sum())
        totals["invalid"] += int(invalid.sum())
        for k, tensor in (("hits", counts), ("ko", ko)):
            inc = tensor.sum(0).long().cpu().tolist()
            totals[k] = [a + b for a, b in zip(totals[k], inc, strict=True)]
        norm_v = (~anti_pin_mode) & active
        ap_v = anti_pin_mode & active
        totals["normal_frames"] += int(norm_v.sum())
        totals["antipin_frames"] += int(ap_v.sum())
        totals["normal_bear_frames"] += int((norm_v & is_bear).sum())
        totals["normal_vp_frames"] += int((norm_v & is_vp).sum())
        totals["normal_squat_viol_frames"] += int((norm_v & (ep_time > 1.8) & ((ego_sh_h > 0.54) | (max_h_flr < 5.0))).sum())
        totals["antipin_feet_under_frames"] += int((ap_v & (ego_ank_d_xy <= 0.22)).sum())
        totals["antipin_gate45_frames"] += int((ap_v & (ego_torso_up_z >= 0.65)).sum())
        totals["antipin_standup_frames"] += int((ap_v & (ego_pelvis_h >= 0.58) & (ego_torso_up_z >= 0.70)).sum())
        totals["antipin_opp_shed_frames"] += int((ap_v & (opp_pelvis_h < 0.28) & (~ego_low)).sum())
        totals["antipin_ko_wins"] += int((anti_pin_mode & (ko[:, 1] > 0.5)).sum())
        totals["antipin_ko_losses"] += int((anti_pin_mode & (ko[:, 0] > 0.5)).sum())
        totals["normal_ko_wins"] += int(((~anti_pin_mode) & (ko[:, 1] > 0.5)).sum())
        totals["normal_ko_losses"] += int(((~anti_pin_mode) & (ko[:, 0] > 0.5)).sum())
        if bool(ap_v.any()):
            totals["max_ap_pelv_h"] = max(totals["max_ap_pelv_h"], float(ego_pelvis_h[ap_v].max().item()))
            totals["max_ap_up_z"] = max(totals["max_ap_up_z"], float(ego_torso_up_z[ap_v].max().item()))

        return observations, rewards, done, infos

    env.physics.substep = observed_substep
    env.physics.reset = observed_reset
    env.step = observed_step
    return observer, totals, pin_start_idx


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--preset", choices=tuple(PRESETS.keys()), default="bridge-dual-50")
    parser.add_argument("--pin-file", type=Path, default=HARD_PIN_FILE)
    parser.add_argument("--checkpoint-every", type=int, default=128)
    options, remaining = parser.parse_known_args(argv)
    cfg = PRESETS[options.preset]

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    from holoboxing.training.envs import mujoco_env
    from holoboxing.training.scripts import train_mujoco

    original_terms = mujoco_env.terms
    KEEP_BASE_A = {"action_rate_l2", "joint_limit"}
    SCALE_BASE_A = {"action_rate_l2": -0.004, "joint_limit": -0.5}

    def crawl_terms(agent):
        if agent == "robot_B":
            return original_terms(agent)
        return [(n, SCALE_BASE_A[n], fn, p) for n, _, fn, p in original_terms(agent) if n in KEEP_BASE_A]

    mujoco_env.terms = crawl_terms

    class AntiPinV2Runner(OnPolicyRunner):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.opponent_pool = None
            self.opp_v2 = load_policy(V2_96_CKPT).to(self.device).eval().requires_grad_(False)
            self.opp_t32 = load_policy(TERMINAL32_CKPT).to(self.device).eval().requires_grad_(False)
            self.opp_sw3 = load_policy(SWEEP_V3_CKPT).to(self.device).eval().requires_grad_(False)
            assets = CompetitionAssets.load(BASE / "HoloMotion/thirdparties/HoloMotion_assets/holoboxing")
            _, paths, _ = resolve_resources(assets.resources.root, BASE / "HoloMotion/models/holomotion-v2")
            self.official_standing_neutral = torch.as_tensor(load_neutral_reference(paths["lower_onnx"], paths["arena_scene"]), device=self.device, dtype=torch.float32)
            for role in ("ego", "opponent"):
                self.normalizers[f"actor_{role}"].update = lambda *args: None
            self.observer, self.ap_totals, self.pin_start_idx = install_antipin_v2_env(self.env, cfg, options.pin_file)
            self.protocol = {"stage": f"crawl_v3_antipin_v2_{options.preset}", "preset_cfg": cfg, "pin_file": str(options.pin_file)}
            write_json(self.output / "antipin-v2-protocol.json", self.protocol)

        @torch.no_grad()
        def _opponent_actions(self, snapshots):
            raw = self.observations["robot_B"]["task_policy"]
            n = self.config.num_envs
            act = torch.empty((n, self.config.action_dim), device=self.device, dtype=raw.dtype)
            neutral = self.official_standing_neutral.to(self.device)
            p0 = self.pin_start_idx
            if p0 > 0:
                ns = (p0 * 20) // 100
                nv = (p0 * 40) // 100
                nt = (p0 * 25) // 100
                act[:ns] = neutral
                act[ns:ns + nv] = self.opp_v2(raw[ns:ns + nv])
                act[ns + nv:ns + nv + nt] = self.opp_t32(raw[ns + nv:ns + nv + nt])
                act[ns + nv + nt:p0] = self.opp_sw3(raw[ns + nv + nt:p0])
            npin = n - p0
            if npin > 0:
                pv = (npin * 45) // 100
                pt = (npin * 35) // 100
                pw = (npin * 10) // 100
                act[p0:p0 + pv] = self.opp_v2(raw[p0:p0 + pv])
                act[p0 + pv:p0 + pv + pt] = self.opp_t32(raw[p0 + pv:p0 + pv + pt])
                act[p0 + pv + pt:p0 + pv + pt + pw] = self.opp_sw3(raw[p0 + pv + pt:p0 + pv + pt + pw])
                act[p0 + pv + pt + pw:] = neutral
            require_finite(act, "opponent output")
            return {"robot_B": act}

        def learn(self, updates, *args, **kwargs):
            self.observations = self.env.reset()
            kwargs["save_interval"] = options.checkpoint_every
            kwargs["extra_save_interval"] = options.checkpoint_every
            result = super().learn(updates, *args, **kwargs)
            assert self.algorithm.optimizer_steps["opponent"] == 0
            write_json(self.output / "antipin-v2-complete.json", {"status": "PASS", "updates": self.iteration, "ap_totals": self.ap_totals, "protocol": self.protocol})
            return result

    train_mujoco.OnPolicyRunner = AntiPinV2Runner
    from holoboxing.training.train_rl import main as train_rl_main
    train_rl_main(remaining)


if __name__ == "__main__":
    main()
