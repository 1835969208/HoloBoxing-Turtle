"""Exact 200 Hz physical contact observer for all-fours bent-elbow crawling,
low ground-hugging horizontal arm punches to opponent's ankles, and ankle ramming.

Reuses the exact normal_forces kernel from strike_scoring alongside the untouched
OfficialContactScorer (production 200 Hz 5 N*s hand referee + official 3.0s <0.30m KO).
Zero changes to MuJoCo physics, materials, or official scoring rules.
"""

import numpy as np
import torch
import warp as wp

import strike_scoring

NUM_SLOTS = 10
# Slot index semantics (for robot_A = p1_ attacking robot_B = p2_):
#   0: p1 left hand/wrist     <-> arena floor (left hand/forearm support)
#   1: p1 right hand/wrist    <-> arena floor (right hand/forearm support)
#   2: p1 left elbow          <-> arena floor (left bent-elbow ground support)
#   3: p1 right elbow         <-> arena floor (right bent-elbow ground support)
#   4: p1 left hand/wrist     <-> p2 left/right ankle (left low punch hitting opp ankle)
#   5: p1 right hand/wrist    <-> p2 left/right ankle (right low punch hitting opp ankle)
#   6: p1 arm/hand/elbow      <-> p2 knee/lower-leg (plus elbow <-> opp ankle)
#   7: p1 body/head/sh/legs   <-> p2 ankle/knee (crawl-ramming into opp ankles/lower legs)
#   8: p1 knees/ankles        <-> arena floor (lower limbs grounded for all-fours crawl)
#   9: p1 pelvis/torso        <-> arena floor (collapsed trunk on floor detector)


@wp.kernel
def accumulate_crawl_slots(
    count: wp.array(dtype=int),
    worlds: wp.array(dtype=int),
    geoms: wp.array(dtype=wp.vec2i),
    distances: wp.array(dtype=float),
    local_forces: wp.array(dtype=wp.spatial_vector),
    slot_map: wp.array2d(dtype=int),
    out_max_force: wp.array2d(dtype=float),
    out_impulse: wp.array2d(dtype=float),
    dt: float,
):
    c = wp.tid()
    if c >= count[0]:
        return
    if distances[c] > 0.002:
        return
    pair = geoms[c]
    g0, g1 = pair[0], pair[1]
    if g0 < 0 or g1 < 0:
        return
    slot = slot_map[g0, g1]
    if slot < 0:
        slot = slot_map[g1, g0]
    if slot < 0:
        return
    world = worlds[c]
    fn = wp.max(local_forces[c][0], 0.0)
    if fn > 0.0:
        wp.atomic_max(out_max_force, world, slot, fn)
        wp.atomic_add(out_impulse, world, slot, fn * dt)


def build_crawl_slot_map(model):
    ngeom = model.ngeom
    mapping = np.full((ngeom, ngeom), -1, dtype=np.int32)

    floor_geoms = [g for g in range(ngeom) if (model.geom(g).name or "") == "smpl_ring_baseLink"]
    assert floor_geoms, "Arena floor geom smpl_ring_baseLink not found"

    p1_lhand = {
        "p1_left_rubber_hand",
        "p1_left_wrist_yaw_link",
        "p1_left_wrist_pitch_link",
        "p1_left_wrist_roll_link",
    }
    p1_rhand = {
        "p1_right_rubber_hand",
        "p1_right_wrist_yaw_link",
        "p1_right_wrist_pitch_link",
        "p1_right_wrist_roll_link",
    }
    p1_lelbow = {"p1_left_elbow_link"}
    p1_relbow = {"p1_right_elbow_link"}
    p1_lower_limbs = {
        "p1_left_knee_link",
        "p1_left_ankle_pitch_link",
        "p1_left_ankle_roll_link",
        "p1_right_knee_link",
        "p1_right_ankle_pitch_link",
        "p1_right_ankle_roll_link",
    }
    p1_trunk = {"p1_pelvis", "p1_torso_link"}
    p1_ram_bodies = {
        "p1_head_link",
        "p1_torso_link",
        "p1_pelvis",
        "p1_waist_yaw_link",
        "p1_waist_roll_link",
        "p1_left_shoulder_pitch_link",
        "p1_left_shoulder_roll_link",
        "p1_left_shoulder_yaw_link",
        "p1_right_shoulder_pitch_link",
        "p1_right_shoulder_roll_link",
        "p1_right_shoulder_yaw_link",
        "p1_left_hip_pitch_link",
        "p1_left_hip_roll_link",
        "p1_left_hip_yaw_link",
        "p1_right_hip_pitch_link",
        "p1_right_hip_roll_link",
        "p1_right_hip_yaw_link",
        "p1_left_knee_link",
        "p1_left_ankle_pitch_link",
        "p1_left_ankle_roll_link",
        "p1_right_knee_link",
        "p1_right_ankle_pitch_link",
        "p1_right_ankle_roll_link",
    }

    p2_ankles = {
        "p2_left_ankle_roll_link",
        "p2_left_ankle_pitch_link",
        "p2_right_ankle_roll_link",
        "p2_right_ankle_pitch_link",
    }
    p2_knees = {
        "p2_left_knee_link",
        "p2_right_knee_link",
    }

    body_of = [model.body(int(model.geom_bodyid[g])).name or "" for g in range(ngeom)]
    p2_ankle_geoms = [g for g in range(ngeom) if body_of[g] in p2_ankles and model.geom_contype[g] > 0]
    p2_knee_geoms = [g for g in range(ngeom) if body_of[g] in p2_knees and model.geom_contype[g] > 0]
    p2_lowleg_geoms = p2_ankle_geoms + p2_knee_geoms

    counts = [0] * NUM_SLOTS
    for g in range(ngeom):
        if model.geom_contype[g] == 0:
            continue
        bn = body_of[g]
        if bn in p1_lhand:
            for fg in floor_geoms:
                mapping[g, fg] = 0
                counts[0] += 1
            for tg in p2_ankle_geoms:
                mapping[g, tg] = 4
                counts[4] += 1
            for tg in p2_knee_geoms:
                mapping[g, tg] = 6
                counts[6] += 1
        elif bn in p1_rhand:
            for fg in floor_geoms:
                mapping[g, fg] = 1
                counts[1] += 1
            for tg in p2_ankle_geoms:
                mapping[g, tg] = 5
                counts[5] += 1
            for tg in p2_knee_geoms:
                mapping[g, tg] = 6
                counts[6] += 1
        elif bn in p1_lelbow:
            for fg in floor_geoms:
                mapping[g, fg] = 2
                counts[2] += 1
            for tg in p2_lowleg_geoms:
                mapping[g, tg] = 6
                counts[6] += 1
        elif bn in p1_relbow:
            for fg in floor_geoms:
                mapping[g, fg] = 3
                counts[3] += 1
            for tg in p2_lowleg_geoms:
                mapping[g, tg] = 6
                counts[6] += 1

        if bn in p1_ram_bodies:
            for tg in p2_lowleg_geoms:
                mapping[g, tg] = 7
                counts[7] += 1
        if bn in p1_lower_limbs:
            for fg in floor_geoms:
                mapping[g, fg] = 8
                counts[8] += 1
        if bn in p1_trunk:
            for fg in floor_geoms:
                mapping[g, fg] = 9
                counts[9] += 1

    assert all(c > 0 for c in counts), f"Missing crawl contact geom pairs: {counts}"
    return mapping


class CrawlContactObserver:
    """Observes every 200 Hz substep for official scoring + crawl/elbow/low-punch/ankle-ramming forces."""

    def __init__(self, physics):
        self.physics = physics
        self.official = strike_scoring.OfficialContactScorer(physics)
        self.worlds = physics.num_envs
        self.device = physics.device
        self.wp_device = str(self.device)
        slot_np = build_crawl_slot_map(physics.host)
        self.slot_map = wp.array(slot_np, dtype=int, device=self.wp_device)
        self.max_force = wp.zeros((self.worlds, NUM_SLOTS), dtype=float, device=self.wp_device)
        self.impulse = wp.zeros((self.worlds, NUM_SLOTS), dtype=float, device=self.wp_device)
        self.last_max_force = torch.zeros((self.worlds, NUM_SLOTS), device=self.device)
        self.last_impulse = torch.zeros((self.worlds, NUM_SLOTS), device=self.device)

    def reset(self, ids):
        self.official.reset(ids)

    def begin_control_step(self):
        self.official.begin_control_step()
        self.max_force.zero_()
        self.impulse.zero_()

    def observe(self):
        self.official.observe()
        data = self.physics.data
        wp.launch(
            accumulate_crawl_slots,
            dim=data.naconmax,
            inputs=[
                data.nacon,
                data.contact.worldid,
                data.contact.geom,
                data.contact.dist,
                self.official.local_forces,
                self.slot_map,
                self.max_force,
                self.impulse,
                0.005,
            ],
            device=self.wp_device,
        )

    def finish_control_step(self):
        self.last_max_force = wp.to_torch(self.max_force).clone()
        self.last_impulse = wp.to_torch(self.impulse).clone()
        return self.last_max_force, self.last_impulse
