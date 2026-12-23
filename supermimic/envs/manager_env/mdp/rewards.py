"""Tracking rewards shared by the simulator and imagined rollouts."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from supermimic.envs.manager_env.mdp import terrain
from supermimic.utils.rotations import mm3, mv3, rot_angle_sq, yaw_mat
from supermimic.utils.timing import CONTROL_DT

CONTACT_Z = 0.045
MAX_STEP_REWARD = (4 * 1.0 + 2 * 0.5) * CONTROL_DT


@dataclass
class RewardCfg:
    body_pos_std: float = 0.3
    body_ori_std: float = 0.4
    body_linvel_std: float = 1.0
    body_angvel_std: float = 3.14
    root_pos_std: float = 0.3
    root_ori_std: float = 0.4
    w_body_pos: float = 1.0
    w_body_ori: float = 1.0
    w_body_linvel: float = 1.0
    w_body_angvel: float = 1.0
    w_root_pos: float = 0.5
    w_root_ori: float = 0.5
    w_action_rate: float = -0.1
    w_joint_limit: float = -2.0
    soft_limit_factor: float = 0.9
    term_height: float = 0.25
    term_tilt: float = 0.8
    term_height_soft_width: float = 0.02
    term_tilt_soft_width: float = 0.04
    w_wrist: float = 0.0
    wrist_std: float = 0.05
    """--wrist_kernel: extra position kernel w_wrist exp(-e / wrist_std^2) on the wrists (e: mean squared error)."""
    wrist_frame: str = "world"
    """--wrist_frame pelvis: the wrist kernels compare wrist poses in the robot's / reference's own pelvis frame, so leg
    and root errors do not count (world: positions against the root-re-anchored reference, as the body kernels)."""
    w_wrist_ori: float = 0.0
    wrist_ori_std: float = 0.3
    """--wrist_ori_kernel: wrist orientation kernel w_wrist_ori exp(-e / wrist_ori_std^2) (e: mean squared angle)."""
    w_rate_ref: float = 0.0
    """--rate_ref: weight (<= 0) of the leg joints' setpoint change beyond the reference's, sum over legs of
    (alpha (a - a_prev) - qd_ref dt)^2 (rad^2): fast motion the reference asks for is not penalized."""
    w_foot: float = 0.0
    foot_w_std: float = 1.5
    foot_v_std: float = 0.3
    """--foot_stance: bounded reward w_foot c_ref exp(-|w_f - w_ref|^2 / foot_w_std^2 - |v_f - v_ref|^2 / foot_v_std^2)
    per foot while the reference foot is down: rocking and slipping against the reference foot's own motion."""
    contact_floor: bool = False
    """--contact_floor: the contact reward's simulated contact indicator against the clip's own foot floor (as the
    reference's), not the fixed CONTACT_Z (the RP1 standing ankle origin sits at 4.2-4.7 cm, LAFAN1 at 6-7 cm)."""
    soft_termination_mode: str = "independent"
    termination_softness: float = 0.05


def tracking_kernel(squared_error, std):
    return torch.exp(-squared_error / std**2)


def body_position(reference, actual, std):
    error = ((reference - actual) ** 2).sum(-1).mean(-1)
    return tracking_kernel(error, std), error


def body_orientation(reference, actual, std):
    error = rot_angle_sq(reference, actual).mean(-1)
    return tracking_kernel(error, std), error


def body_linear_velocity(reference, actual, std):
    error = ((reference - actual) ** 2).sum(-1).mean(-1)
    return tracking_kernel(error, std), error


def body_angular_velocity(reference, actual, std):
    error = ((reference - actual) ** 2).sum(-1).mean(-1)
    return tracking_kernel(error, std), error


def root_position(reference, actual, std):
    error = ((reference - actual) ** 2).sum(-1)
    return tracking_kernel(error, std), error


def root_orientation(reference, actual, std):
    error = rot_angle_sq(reference, actual)
    return tracking_kernel(error, std), error


def action_rate(a, a_prev):
    return ((a - a_prev) ** 2).sum(-1)


def joint_limits(q, soft_lo, soft_hi):
    return (torch.relu(q - soft_hi) + torch.relu(soft_lo - q)).sum(-1)


def wrist_tracking(mdp, track, p, R, rp, rR, bp, bR, mbp, mbR, ref_bp, ref_bR):
    c = mdp.cfg
    W = mdp.wrists
    if c.wrist_frame == "pelvis":
        Rt, rRt = R.transpose(-1, -2).unsqueeze(-3), rR.transpose(-1, -2).unsqueeze(-3)
        wp = mv3(Rt, bp[..., W, :] - p.unsqueeze(-2))
        wp_ref = mv3(rRt, mbp[..., W, :] - rp.unsqueeze(-2))
        wR, wR_ref = mm3(Rt, bR[..., W, :, :]), mm3(rRt, mbR[..., W, :, :])
    else:
        wp, wp_ref, wR, wR_ref = bp[..., W, :], ref_bp[..., W, :], bR[..., W, :, :], ref_bR[..., W, :, :]
    if c.w_wrist > 0:
        e_wr = ((wp_ref - wp) ** 2).sum(-1).mean(-1)
        track = track + c.w_wrist * tracking_kernel(e_wr, c.wrist_std)
    if c.w_wrist_ori > 0:
        e_wo = rot_angle_sq(wR_ref, wR).mean(-1)
        track = track + c.w_wrist_ori * tracking_kernel(e_wo, c.wrist_ori_std)
    return track


def reference_action_rate(mdp, f, a, a_prev):
    L = mdp.legs
    e_rate = (mdp.alpha[L] * (a - a_prev)[..., L] - mdp.motion.qd[f][..., L] * CONTROL_DT) ** 2
    return e_rate.sum(-1)


def foot_stance(mdp, f, bv, bw, mbv, mbw, ref_contact):
    c, feet = mdp.cfg, mdp.feet
    e_w = ((bw - mbw)[..., feet, :] ** 2).sum(-1) / c.foot_w_std**2
    e_v = ((bv - mbv)[..., feet, :] ** 2).sum(-1) / c.foot_v_std**2
    return (ref_contact[f] * torch.exp(-e_w - e_v)).mean(-1)


def foot_contact(mdp, f, bp, bv, mbp, ref_contact):
    m, feet = mdp.motion, mdp.feet
    fz, rz = bp[..., feet, 2], mbp[..., feet, 2]
    if terrain.enabled:
        fz = fz - terrain.top(m.terrain_boxes[m.clip_id[f]], bp[..., feet, 0], bp[..., feet, 1])
    z_on = m.ref_floor[f] + m.ref_margin if mdp.cfg.contact_floor else CONTACT_Z
    c_sim = torch.sigmoid((z_on - fz) / 0.005)
    c_ref = ref_contact[f] if ref_contact is not None else (rz < CONTACT_Z).float()
    slip = (bv[..., feet, :2] ** 2).sum(-1)
    return ((1 - (c_sim - c_ref) ** 2) + c_ref * torch.exp(-slip / 0.3**2)).mean(-1)


DEFAULT_FUNCTIONS = {
    "body_position": body_position,
    "body_orientation": body_orientation,
    "body_linear_velocity": body_linear_velocity,
    "body_angular_velocity": body_angular_velocity,
    "root_position": root_position,
    "root_orientation": root_orientation,
    "action_rate": action_rate,
    "joint_limits": joint_limits,
    "wrist_tracking": wrist_tracking,
    "reference_action_rate": reference_action_rate,
    "foot_stance": foot_stance,
    "foot_contact": foot_contact,
}


def reward(self, S, f, a, a_prev, terms: bool = False, w_contact: float = 0.0):
    """Per-step reward (already multiplied by dt) comparing S with reference frame f.

    ``w_contact`` > 0 adds the InstantTrack contact term: a smooth foot-contact indicator (ankle-roll
    origin below 4.5 cm) matched to the reference's contact state, plus low horizontal foot speed while
    the reference foot is down. Evaluation keeps ``w_contact = 0``, i.e. the paper's reward."""
    c, m = self.cfg, self.motion
    p, R, v, w, q, qd = S
    bp, bR, bv, bw = self.kin.forward(p, R, v, w, q, qd)
    rp, rR = m.root_p[f], m.root_R[f]
    # reference bodies re-anchored to the robot's root (xy + yaw), as in BeyondMimic
    dR = yaw_mat(mm3(R, rR.transpose(-1, -2)))
    anchor = torch.cat((p[..., :2], rp[..., 2:3]), -1)
    mbp, mbR, mbv, mbw = m.bodies(f)
    ref_bp = anchor.unsqueeze(-2) + mv3(dR.unsqueeze(-3), mbp - rp.unsqueeze(-2))
    ref_bR = mm3(dR.unsqueeze(-3), mbR)
    fn = self.reward_functions
    r_pos, e_pos = fn["body_position"](ref_bp, bp, c.body_pos_std)
    r_ori, e_ori = fn["body_orientation"](ref_bR, bR, c.body_ori_std)
    r_lv, _ = fn["body_linear_velocity"](mbv, bv, c.body_linvel_std)
    r_av, _ = fn["body_angular_velocity"](mbw, bw, c.body_angvel_std)
    r_rp, e_rp = fn["root_position"](rp, p, c.root_pos_std)
    r_ro, _ = fn["root_orientation"](rR, R, c.root_ori_std)
    r_track = (
        c.w_body_pos * r_pos
        + c.w_body_ori * r_ori
        + c.w_body_linvel * r_lv
        + c.w_body_angvel * r_av
        + c.w_root_pos * r_rp
        + c.w_root_ori * r_ro
    )
    if c.w_wrist > 0 or c.w_wrist_ori > 0:
        r_track = fn["wrist_tracking"](self, r_track, p, R, rp, rR, bp, bR, mbp, mbR, ref_bp, ref_bR)
    r_rate = fn["action_rate"](a, a_prev)
    r_lim = fn["joint_limits"](q, self.soft_lo, self.soft_hi)
    r = (r_track + c.w_action_rate * r_rate + c.w_joint_limit * r_lim) * CONTROL_DT
    if c.w_rate_ref != 0:
        r = r + c.w_rate_ref * fn["reference_action_rate"](self, f, a, a_prev) * CONTROL_DT
    ref_contact = getattr(m, "ref_contact", None)
    if c.w_foot > 0:
        r = r + c.w_foot * fn["foot_stance"](self, f, bv, bw, mbv, mbw, ref_contact) * CONTROL_DT
    if w_contact > 0:
        r = r + w_contact * fn["foot_contact"](self, f, bp, bv, mbp, ref_contact) * CONTROL_DT
    if terms:
        return r, {
            "track": r_track * CONTROL_DT,
            "e_body_pos": e_pos,
            "e_body_ori": e_ori,
            "e_root_pos": e_rp,
            "action_rate": r_rate,
            "joint_limit": r_lim,
        }
    return r
