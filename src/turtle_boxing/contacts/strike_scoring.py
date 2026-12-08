"""Measured batched contact adapter to the unchanged official v6 referee."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import warp as wp

from holoboxing.evaluation.runtime.scene import BoxingMatchScene
from holoboxing.evaluation.runtime.hand_hit_rules import hand_index, target_part, scoring_config, configured_thresholds
from holoboxing.evaluation.runtime.rules import MatchStateMachine


@wp.kernel
def normal_forces(
    count: wp.array(dtype=int),
    worlds: wp.array(dtype=int),
    dimensions: wp.array(dtype=int),
    addresses: wp.array2d(dtype=int),
    friction: wp.array2d(dtype=float),
    constraint_count: wp.array(dtype=int),
    constraint_force: wp.array2d(dtype=float),
    output: wp.array(dtype=wp.spatial_vector),
):
    c = wp.tid()
    if c >= count[0]:
        return
    world, dimension = worlds[c], dimensions[c]
    value = wp.spatial_vector()
    if dimension == 1:
        address = addresses[c, 0]
        if address >= 0 and address < constraint_count[world]:
            value[0] = constraint_force[world, address]
    else:
        # Same normal component as mjw.contact_force, including native batched
        # edge addresses; never integrate friction or the world-force magnitude.
        for i in range(dimension - 1):
            a, b = addresses[c, 2 * i], addresses[c, 2 * i + 1]
            positive, negative = float(0.0), float(0.0)
            if a >= 0 and a < constraint_count[world]:
                positive = constraint_force[world, a]
            if b >= 0 and b < constraint_count[world]:
                negative = constraint_force[world, b]
            value[0] += positive + negative
            value[i+1] = (positive - negative) * friction[c, i]
    output[c] = value


@wp.kernel
def batched_samples(
    ordered_contacts: wp.array(dtype=int),
    world_offsets: wp.array(dtype=int),
    geoms: wp.array(dtype=wp.vec2i),
    distances: wp.array(dtype=float),
    positions: wp.array(dtype=wp.vec3),
    frames: wp.array(dtype=wp.mat33),
    local_forces: wp.array(dtype=wp.spatial_vector),
    slot_map: wp.array2d(dtype=int),
    geom_body: wp.array(dtype=int),
    cvel: wp.array2d(dtype=wp.spatial_vector),
    com: wp.array2d(dtype=wp.vec3),
    roots: wp.array(dtype=int),
    thresholds: wp.array(dtype=float),
    output: wp.array3d(dtype=float),
):
    world, slot = wp.tid()
    touching, best_force, best_speed = float(0.0), float(-1.0), float(0.0)
    best_position = wp.vec3(0.0)
    normal_sum = float(0.0)
    best_valid = float(0.0)
    # One thread per semantic slot retains the official first-contact tie
    # handling and float32 summation order; no cross-world atomic reductions.
    for position_index in range(world_offsets[world], world_offsets[world+1]):
        contact = ordered_contacts[position_index]
        pair = geoms[contact]
        if pair[0] < 0 or pair[1] < 0 or distances[contact] > 0.0:
            continue
        for direction in range(2):
            strike, target = pair[direction], pair[1 - direction]
            if slot_map[strike, target] != slot:
                continue
            touching = 1.0
            value = local_forces[contact]
            force = wp.length(wp.vec3(value[0], value[1], value[2]))
            normal_sum += wp.max(value[0], 0.0)
            a, b = geom_body[strike], geom_body[target]
            va, vb = cvel[world, a], cvel[world, b]
            la = wp.vec3(va[3], va[4], va[5]) + wp.cross(wp.vec3(va[0], va[1], va[2]), positions[contact] - com[world, roots[a]])
            lb = wp.vec3(vb[3], vb[4], vb[5]) + wp.cross(wp.vec3(vb[0], vb[1], vb[2]), positions[contact] - com[world, roots[b]])
            frame = frames[contact]
            axis = wp.vec3(frame[0, 0], frame[0, 1], frame[0, 2])
            if direction == 1:
                axis = -axis
            speed = wp.max(0.0, wp.dot(la - lb, axis))
            # These legacy flags select diagnostic representatives only. The
            # shared impulse referee does not use force/speed hard gates.
            valid = float(force >= thresholds[0] and speed >= thresholds[1])
            if valid > best_valid or (valid == best_valid and force > best_force):
                best_force, best_speed, best_valid = force, speed, valid
                best_position = positions[contact]
    output[world, slot, 0] = touching
    output[world, slot, 1] = wp.max(0.0, best_force)
    output[world, slot, 2] = best_speed
    output[world, slot, 3] = best_position[0]
    output[world, slot, 4] = best_position[1]
    output[world, slot, 5] = best_position[2]
    output[world, slot, 6] = best_valid
    output[world, slot, 7] = normal_sum


def semantic_slots(model):
    # These are the official scene's four hand aliases. Other wrist segments
    # and feet cannot become legal hands merely through substring matching.
    aliases = {'left_wrist_yaw_link': 'left_hand', 'right_wrist_yaw_link': 'right_hand',
               'left_rubber_hand': 'left_hand', 'right_rubber_hand': 'right_hand'}
    scene = SimpleNamespace(model=model)
    mapping = np.full((model.ngeom, model.ngeom), -1, dtype=np.int32)
    keys, semantics, lookup = [], [], {}
    for strike in range(model.ngeom):
        body = model.body(int(model.geom_bodyid[strike])).name or ''
        for role, prefix in enumerate(('p1_', 'p2_')):
            if not body.startswith(prefix) or body[len(prefix):] not in aliases:
                continue
            attack = aliases[body[len(prefix):]]
            for target in range(model.ngeom):
                resolved = BoxingMatchScene._opponent_target_semantic(scene, role, target)
                if resolved is None:
                    continue
                _, link, semantic = resolved
                if target_part(semantic) is None:
                    continue
                key = role, attack, f'{link}:{semantic}'
                if key not in lookup:
                    lookup[key] = len(keys)
                    keys.append(key)
                    semantics.append(semantic)
                mapping[strike, target] = lookup[key]
    if not keys:
        raise ValueError('No official hand/target collision slots')
    return mapping, keys, semantics


def referee_samples(referees, values, keys, semantics, now, dt=.005):
    """Pack measured semantic slots and dispatch the production CPU referee."""
    worlds = len(referees)
    hits = np.zeros((worlds, 2), dtype=np.float32)
    hand_hits = np.zeros((worlds, 2, 2), dtype=np.float32)
    peaks = np.zeros((worlds, 2, 2), dtype=np.float32)
    touching = np.zeros((worlds, 2, 2), dtype=bool)
    if values.shape != (worlds, len(keys), 8) or len(keys) != len(semantics) or not np.isfinite(values).all():
        raise ValueError('Unaligned/nonfinite physics samples')
    for world, slots in enumerate(values):
        contacts = []
        for index, ((actor, attack, _), semantic, value) in enumerate(zip(keys, semantics, slots)):
            if not value[0]:
                continue
            touching[world, actor, hand_index(attack)] = True
            contacts.append(dict(attacker=actor, defender=1-actor, attacking_body=attack, target_body=semantic,
                                 physical_contact=True, peak_force=float(value[1]), closing_speed=float(value[2]),
                                 position=value[3:6].tolist(), normal_force_sum_n=float(value[7]),
                                 normal_impulse_step_ns=float(value[7]) * dt, sample_dt_s=dt, pair_id=index))
        referee = referees[world]
        referee.contact_diagnostics.clear()
        events = referee._score_physics_sample(now, contacts)
        peaks[world] = referee.hand_gate.window
        for event in events:
            actor = int(event['actor'])
            if event['hand'] not in ('left', 'right'):
                raise ValueError('Unknown official hand event')
            hand = 0 if event['hand'] == 'left' else 1
            hits[world, actor] += 1
            hand_hits[world, actor, hand] += 1
    return hits, hand_hits, peaks, touching


class OfficialContactScorer:
    def __init__(self, physics):
        self.physics = physics
        self.worlds, self.device = physics.num_envs, physics.device
        mapping, self.keys, self.semantics = semantic_slots(physics.host)
        self.mapping = wp.array(mapping, device=str(self.device))
        self.geom_body = wp.array(physics.host.geom_bodyid.astype(np.int32), device=str(self.device))
        self.roots = wp.array(physics.host.body_rootid.astype(np.int32), device=str(self.device))
        self.local_forces = wp.zeros(physics.data.naconmax, dtype=wp.spatial_vector, device=str(self.device))
        self.thresholds = wp.array(np.asarray(configured_thresholds(), np.float32), device=str(self.device))
        self.samples = wp.zeros((self.worlds, len(self.keys), 8), device=str(self.device))
        self.referees = [MatchStateMachine() for _ in range(self.worlds)]
        self.dt = float(physics.host.opt.timestep)
        if abs(self.dt - .005) > 1e-12 or scoring_config()['normal_impulse_threshold_ns'] != 5:
            raise ValueError('Official 200Hz / 5Ns contract changed')
        self.lifetime_hits = np.zeros((self.worlds, 2), dtype=np.int64)
        self.begin_control_step()
        self.last_samples = None

    def begin_control_step(self):
        self.hits = np.zeros((self.worlds, 2), dtype=np.float32)
        self.hand_hits = np.zeros((self.worlds, 2, 2), dtype=np.float32)
        self.peak_impulse = np.zeros((self.worlds, 2, 2), dtype=np.float32)
        self.touching = np.zeros((self.worlds, 2, 2), dtype=bool)
        self.events = []

    def reset(self, ids):
        now = self.physics.steps * self.dt
        for index in ids.detach().cpu().tolist():
            self.referees[index].reset(now)
        # Per-control-step counts are deliberately retained if a terminal
        # transition just scored. The next step clears them before collection.

    def measure(self):
        p, d = self.physics, self.physics.data
        p.check_capacity()
        count = int(wp.to_torch(d.nacon)[0])
        worlds = wp.to_torch(d.contact.worldid)[:count]
        if bool(((worlds < 0) | (worlds >= self.worlds)).any()):
            raise RuntimeError('Invalid world id in measured contact pool')
        # Stable ordering preserves production summation/tie order, while
        # avoiding one global contact scan for every world/semantic slot.
        ordered = torch.argsort(worlds, stable=True).to(torch.int32)
        counts = torch.bincount(worlds.long(), minlength=self.worlds)
        offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0))).to(torch.int32)
        wp.launch(normal_forces, dim=d.naconmax, inputs=[d.nacon, d.contact.worldid, d.contact.dim,
                  d.contact.efc_address, wp.from_torch(wp.to_torch(d.contact.friction)), d.nefc, d.efc.force, self.local_forces], device=str(self.device))
        wp.launch(batched_samples, dim=(self.worlds, len(self.keys)), inputs=[wp.from_torch(ordered), wp.from_torch(offsets),
                  d.contact.geom, d.contact.dist, d.contact.pos, d.contact.frame, self.local_forces,
                  self.mapping, self.geom_body, d.cvel, d.subtree_com, self.roots, self.thresholds, self.samples], device=str(self.device))
        values = self.samples.numpy()
        if not np.isfinite(values).all():
            raise FloatingPointError('Nonfinite measured official contact samples')
        self.last_samples = values
        return values

    def observe(self):
        values = self.measure()
        now = self.physics.steps * self.dt
        # Shared production referee owns expiry, cooldown and consumed impulse.
        hits, hands, peaks, touching = referee_samples(self.referees, values, self.keys, self.semantics, now, self.dt)
        self.hits += hits
        self.hand_hits += hands
        self.peak_impulse = np.maximum(self.peak_impulse, peaks)
        self.touching |= touching
        self.lifetime_hits += hits.astype(np.int64)
        for world, referee in enumerate(self.referees):
            for event in referee.contact_diagnostics:
                if event['valid']:
                    self.events.append(dict(world=world, **event))

    def tensors(self):
        return {name: torch.as_tensor(getattr(self, name), device=self.device).clone()
                for name in ('hits', 'hand_hits', 'peak_impulse', 'touching')}
