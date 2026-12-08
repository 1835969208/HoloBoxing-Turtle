"""Exact 200 Hz physical contact observer for fast-punch-v1:
  - Runs the untouched production 200 Hz referee (strike_scoring.OfficialContactScorer: 5 N*s / 20 ms / 200 ms cooldown)
  - Simultaneously measures per-hand normal force & 20 ms normal impulse specifically against:
      Slot 0: p1 left hand/glove  <-> p2 pelvis
      Slot 1: p1 right hand/glove <-> p2 pelvis
      Slot 2: p1 left hand/glove  <-> p2 torso/chest
      Slot 3: p1 right hand/glove <-> p2 torso/chest
      Slot 4: p1 left hand/glove  <-> p2 head
      Slot 5: p1 right hand/glove <-> p2 head
      Slot 6: p1 torso/pelvis/head/hips/shoulders <-> arena floor (sprawl detector)

Zero modifications to MuJoCo physics, materials, or official scoring rules.
"""

import numpy as np
import torch
import warp as wp

import strike_scoring


@wp.kernel
def accumulate_fast_punch_slots(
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


def build_fast_punch_slot_map(model, include_arm_blocks: bool = False):
    """Map geom pairs to 7 (default) or 9 (include_arm_blocks=True) physical slots for robot_A (p1_).

    Slots:
      0: p1 left hand  <-> p2 pelvis
      1: p1 right hand <-> p2 pelvis
      2: p1 left hand  <-> p2 torso/chest
      3: p1 right hand <-> p2 torso/chest
      4: p1 left hand  <-> p2 head
      5: p1 right hand <-> p2 head
      6: p1 sprawl     <-> arena floor
      7: p1 left hand  <-> p2 arm/shoulder/elbow/wrist/glove (unscored guard block, when include_arm_blocks=True)
      8: p1 right hand <-> p2 arm/shoulder/elbow/wrist/glove (unscored guard block, when include_arm_blocks=True)
    """
    ngeom = model.ngeom
    mapping = np.full((ngeom, ngeom), -1, dtype=np.int32)

    floor_geoms = [g for g in range(ngeom) if (model.geom(g).name or "") == "smpl_ring_baseLink"]
    assert floor_geoms, "Arena floor geom smpl_ring_baseLink not found"

    # Official legal hand aliases (matching strike_scoring.semantic_slots)
    p1_lhand = {"p1_left_rubber_hand", "p1_left_wrist_yaw_link"}
    p1_rhand = {"p1_right_rubber_hand", "p1_right_wrist_yaw_link"}

    p1_sprawl_bodies = {
        "p1_pelvis", "p1_torso_link", "p1_head_link", "p1_waist_yaw_link", "p1_waist_roll_link",
        "p1_left_hip_pitch_link", "p1_left_hip_roll_link", "p1_left_hip_yaw_link",
        "p1_right_hip_pitch_link", "p1_right_hip_roll_link", "p1_right_hip_yaw_link",
        "p1_left_shoulder_pitch_link", "p1_right_shoulder_pitch_link",
        "p1_left_shoulder_roll_link", "p1_right_shoulder_roll_link",
    }

    p2_arm_block_links = {
        "left_shoulder_pitch_link", "left_shoulder_roll_link", "left_shoulder_yaw_link",
        "left_elbow_link", "left_wrist_roll_link", "left_wrist_pitch_link",
        "left_wrist_yaw_link", "left_rubber_hand",
        "right_shoulder_pitch_link", "right_shoulder_roll_link", "right_shoulder_yaw_link",
        "right_elbow_link", "right_wrist_roll_link", "right_wrist_pitch_link",
        "right_wrist_yaw_link", "right_rubber_hand",
    }

    body_of = [model.body(int(model.geom_bodyid[g])).name or "" for g in range(ngeom)]

    p2_pelvis_geoms = []
    p2_torso_geoms = []
    p2_head_geoms = []
    p2_arm_geoms = []
    for g in range(ngeom):
        bn = body_of[g]
        if not bn.startswith("p2_"):
            continue
        link = bn[3:]
        mesh_id = int(model.geom_dataid[g]) if model.geom_type[g] == 7 else -1  # mjGEOM_MESH == 7
        mesh_name = model.mesh(mesh_id).name if mesh_id >= 0 else ""
        if mesh_name.startswith("p2_"):
            mesh_name = mesh_name[3:]
        if link == "pelvis" or mesh_name in ("pelvis_contour_link", "pelvis_contour_collision"):
            p2_pelvis_geoms.append(g)
        elif link == "head_link" or mesh_name == "head_link":
            p2_head_geoms.append(g)
        elif link in ("torso_link", "logo_link") or mesh_name == "logo_link":
            p2_torso_geoms.append(g)
        elif include_arm_blocks and link in p2_arm_block_links:
            p2_arm_geoms.append(g)

    nslots = 9 if include_arm_blocks else 7
    counts = [0] * nslots
    for g in range(ngeom):
        bn = body_of[g]
        if bn in p1_lhand:
            for tg in p2_pelvis_geoms:
                mapping[g, tg] = 0
                counts[0] += 1
            for tg in p2_torso_geoms:
                mapping[g, tg] = 2
                counts[2] += 1
            for tg in p2_head_geoms:
                mapping[g, tg] = 4
                counts[4] += 1
            if include_arm_blocks:
                for tg in p2_arm_geoms:
                    mapping[g, tg] = 7
                    counts[7] += 1
        elif bn in p1_rhand:
            for tg in p2_pelvis_geoms:
                mapping[g, tg] = 1
                counts[1] += 1
            for tg in p2_torso_geoms:
                mapping[g, tg] = 3
                counts[3] += 1
            for tg in p2_head_geoms:
                mapping[g, tg] = 5
                counts[5] += 1
            if include_arm_blocks:
                for tg in p2_arm_geoms:
                    mapping[g, tg] = 8
                    counts[8] += 1
        if bn in p1_sprawl_bodies:
            for fg in floor_geoms:
                mapping[g, fg] = 6
                counts[6] += 1

    assert counts[0] > 0 and counts[1] > 0 and counts[2] > 0 and counts[3] > 0 and counts[6] > 0, (
        f"Missing required fast-punch contact geom pairs: {counts}"
    )
    if include_arm_blocks:
        assert counts[7] > 0 and counts[8] > 0, f"Missing p2 arm-block geom pairs: {counts}"
    return mapping


class FastPunchContactObserver:
    """200 Hz contact observer pairing production OfficialContactScorer with pelvis/torso/head (+arm-block) slots."""

    def __init__(self, physics, include_arm_blocks: bool = False):
        self.physics = physics
        self.official = strike_scoring.OfficialContactScorer(physics)
        self.worlds = physics.num_envs
        self.device = physics.device
        self.wp_device = str(self.device)
        self.num_slots = 9 if include_arm_blocks else 7
        slot_np = build_fast_punch_slot_map(physics.host, include_arm_blocks=include_arm_blocks)
        self.slot_map = wp.array(slot_np, dtype=int, device=self.wp_device)
        self.max_force = wp.zeros((self.worlds, self.num_slots), dtype=float, device=self.wp_device)
        self.impulse = wp.zeros((self.worlds, self.num_slots), dtype=float, device=self.wp_device)
        self.last_max_force = torch.zeros((self.worlds, self.num_slots), device=self.device)
        self.last_impulse = torch.zeros((self.worlds, self.num_slots), device=self.device)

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
            accumulate_fast_punch_slots,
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
