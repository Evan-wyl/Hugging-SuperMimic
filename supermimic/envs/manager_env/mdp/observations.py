"""Ordered observation terms used by the policy, critic, and motion tokenizer."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple, get_type_hints

import torch
from hydra.utils import get_method
from mjlab.managers import ObservationGroupCfg as ObsGroup
from mjlab.managers import ObservationTermCfg
from omegaconf import OmegaConf

from supermimic.envs.manager_env.mdp import grip, terrain
from supermimic.envs.manager_env.mdp.commands import SPARSE5_FRAME, TrackingCommand
from supermimic.utils.motion import SPARSE5_ERR
from supermimic.utils.rotations import mat_to_6d, mm3, mv3, so3_log, yaw_mat
from supermimic.utils.timing import reference_stride


@dataclass(frozen=True)
class ReferenceWindow:
    count: int
    interval: float
    start: int

    def __post_init__(self):
        if type(self.count) is not int or self.count < 1:
            raise ValueError("num_future_frames must be a positive integer")
        if type(self.start) is not int or self.start < 0:
            raise ValueError("first_future_frame must be a nonnegative integer")
        reference_stride(self.interval)


@dataclass
class ReferenceObservationTermCfg(ObservationTermCfg):
    requires_state: bool = False
    frame_width: int | None = None


@dataclass
class PolicyCfg(ObsGroup):
    joint_position: ObservationTermCfg | None = None
    joint_velocity: ObservationTermCfg | None = None
    base_angular_velocity: ObservationTermCfg | None = None
    projected_gravity: ObservationTermCfg | None = None
    last_action: ObservationTermCfg | None = None
    reference_root_orientation: ObservationTermCfg | None = None
    hold: ObservationTermCfg | None = None
    keypoint_error: ObservationTermCfg | None = None

    obs_err: str = "none"
    enable_corruption: bool | None = None  # Older saved recipes use the default policy noise.


@dataclass
class PrivilegedCfg(ObsGroup):
    invariant_state: ObservationTermCfg | None = None
    joint_reference_error: ObservationTermCfg | None = None
    body_position_error: ObservationTermCfg | None = None
    root_position_error: ObservationTermCfg | None = None
    reference_root_orientation: ObservationTermCfg | None = None
    simulation_context: ObservationTermCfg | None = None
    reference_goal: ReferenceObservationTermCfg | None = None

    num_future_frames: int | None = None
    dt_future_ref_frames: float | None = None
    first_future_frame: int | None = None


@dataclass
class TokenizerCfg(ObsGroup):
    reference_goal: ReferenceObservationTermCfg | None = None

    interface: str | None = None
    num_future_frames: int | None = None
    dt_future_ref_frames: float | None = None
    first_future_frame: int | None = None


def observation_term_names(cfg_type: type[ObsGroup]) -> tuple[str, ...]:
    """Return the declared term fields in their canonical order."""
    term_types = (ObservationTermCfg | None, ReferenceObservationTermCfg | None)
    return tuple(name for name, annotation in get_type_hints(cfg_type).items() if annotation in term_types)


# Canonical column order for existing models and checkpoints.
POLICY_TERMS = observation_term_names(PolicyCfg)
CRITIC_TERMS = observation_term_names(PrivilegedCfg)


@lru_cache
def default_observation_function(name: str):
    """Resolve a standard observation from its shipped term YAML."""
    terms_dir = Path(__file__).resolve().parents[3] / "config/manager_env/observations/terms"
    term = OmegaConf.load(terms_dir / f"{name}.yaml")[name]
    return get_method(term.func.replace(":", ".", 1))


def validate_terms(group: str, terms: tuple[str, ...]) -> None:
    allowed = {"policy": POLICY_TERMS, "critic": CRITIC_TERMS}[group]
    if not terms or len(set(terms)) != len(terms) or any(term not in allowed for term in terms):
        raise ValueError(f"Invalid {group} observation terms: {terms}")
    if group == "critic" and (terms == ("reference_goal",) or (
        "reference_goal" in terms and terms[-1] != "reference_goal"
    )):
        raise ValueError("Critic reference_goal must follow one or more state terms")


def policy_term_widths(J: int, interface: str, obs_err: str, *, hold_width: int | None = None) -> dict[str, int]:
    hold = grip.hold_dim() if hold_width is None else hold_width
    widths = (J, J, 3, 3, J, 6, hold, obs_err_dim(interface, obs_err))
    return dict(zip(POLICY_TERMS, widths))


def policy_layout(
    J: int, interface: str, obs_err: str, terms: tuple[str, ...] = POLICY_TERMS,
) -> tuple[tuple[str, ...], list[int]]:
    """Return active terms and their raw sensor columns in configured order."""
    widths = policy_term_widths(J, interface, obs_err)
    slices = {}
    offset = 0
    for name, width in widths.items():
        if width:
            slices[name] = slice(offset, offset + width)
            offset += width
    active = tuple(name for name in terms if name in slices)
    if not active:
        raise ValueError("Policy observation requires at least one active term")
    if widths["keypoint_error"] and active[-1] != "keypoint_error":
        raise ValueError("The policy keypoint error must be the final term when enabled by the interface")
    if widths["hold"] and "hold" not in active:
        raise ValueError("Grip training requires the policy hold term")
    columns = [column for name in active for column in range(slices[name].start, slices[name].stop)]
    return active, columns


class ObservationContext(NamedTuple):
    """Batched state and reference indices shared by the configured terms."""

    state: tuple[torch.Tensor, ...]
    frame: torch.Tensor
    xi: torch.Tensor
    previous_action: torch.Tensor | None = None
    joint_offset: torch.Tensor | None = None
    sensed_attitude: torch.Tensor | None = None
    sensed_angular_velocity: torch.Tensor | None = None
    inverse_heading: torch.Tensor | None = None


def _observed_attitude(inputs: ObservationContext) -> torch.Tensor:
    return inputs.state[1] if inputs.sensed_attitude is None else inputs.sensed_attitude


def pack_policy(mdp, inputs: ObservationContext) -> torch.Tensor:
    return torch.cat(tuple(func(mdp, inputs) for func in mdp.policy_functions), dim=-1)


def critic_widths(J: int, tracked_count: int, xi_dim: int) -> tuple[int, ...]:
    context_dim = xi_dim + (terrain.SCAN_DIM - terrain.XI_DIM if terrain.enabled else 0)
    return inv_dim(J), J, tracked_count * 3, 3, 6, context_dim

def obs_err_dim(interface: str = "joint", obs_err: str = "none") -> int:
    """Size of the decoder-only block at the end of the observation (--interface sparse5 / --obs_err kp: MDP.kp_err)."""
    return SPARSE5_ERR if interface == "sparse5" or obs_err == "kp" else 0


def invariant_features(S) -> torch.Tensor:
    """Heading- and position-invariant state features: height, tilt (6D), body-frame velocities, joints."""
    p, R, v, w, q, qd = S
    H = yaw_mat(R)
    Rt = R.transpose(-1, -2)
    return torch.cat(
        (
            p[..., 2:3],
            mat_to_6d(mm3(H.transpose(-1, -2), R)),
            mv3(Rt, v),
            mv3(Rt, w),
            q,
            qd,
        ),
        -1,
    )

def inv_dim(J: int) -> int:
    return 1 + 6 + 3 + 3 + J + J


def joint_position(mdp, inputs: ObservationContext) -> torch.Tensor:
    """Joint positions relative to the default pose, with encoder offsets."""
    return inputs.state[4] - mdp.default_q - inputs.joint_offset


def joint_velocity(mdp, inputs: ObservationContext) -> torch.Tensor:
    return inputs.state[5]


def base_angular_velocity(mdp, inputs: ObservationContext) -> torch.Tensor:
    if inputs.sensed_angular_velocity is not None:
        return inputs.sensed_angular_velocity
    rotation, angular_velocity = inputs.state[1], inputs.state[3]
    return mv3(rotation.transpose(-1, -2), angular_velocity)


def projected_gravity(mdp, inputs: ObservationContext) -> torch.Tensor:
    return -_observed_attitude(inputs)[..., 2, :]  # R^T (0, 0, -1)


def last_action(mdp, inputs: ObservationContext) -> torch.Tensor:
    return inputs.previous_action


def reference_root_orientation(mdp, inputs: ObservationContext) -> torch.Tensor:
    """Reference root orientation expressed in the observed robot root frame."""
    inverse_rotation = _observed_attitude(inputs).transpose(-1, -2)
    reference_rotation = mdp.motion.root_R[inputs.frame]
    if inputs.sensed_attitude is not None:
        return mat_to_6d(inverse_rotation @ reference_rotation)
    return mat_to_6d(mm3(inverse_rotation, reference_rotation))


def hold(mdp, inputs: ObservationContext) -> torch.Tensor:
    return inputs.xi[..., grip.XI_ON : grip.XI_ON + 1]


def keypoint_error(mdp, inputs: ObservationContext) -> torch.Tensor:
    q = inputs.state[4] - inputs.joint_offset
    return mdp.kp_err(_observed_attitude(inputs), q, inputs.frame)


def obs(self, S, a_prev, xi, f) -> torch.Tensor:
    """Assemble noise-free policy observations from the configured terms."""
    joint_offset = xi[..., 1 : 1 + S[4].shape[-1]]
    return pack_policy(self, ObservationContext(S, f, xi, previous_action=a_prev, joint_offset=joint_offset))


def kp_err(self, R, q, f) -> torch.Tensor:
    """--interface sparse5 observation block: wrist / ankle position errors (4 x 3), their so3_log orientation errors
    (4 x 3) and the head orientation error (3) of the robot (forward kinematics of the joint positions q for the
    root attitude R) against reference frame f, each side relative to its own pelvis heading frame."""
    m, kp = self.motion, self.motion.kp[1:]  # head, wrists, ankles
    bp, bR = self.kin.pose(mm3(yaw_mat(R).transpose(-1, -2), R), q, kp)
    Ht = yaw_mat(m.root_R[f]).transpose(-1, -2).unsqueeze(-3)
    rp = mv3(Ht, m.kp_p[f][..., 1:, :] - m.root_p[f].unsqueeze(-2))
    rR = mm3(Ht, m.kp_R[f][..., 1:, :, :])
    e_R = so3_log(mm3(rR.transpose(-1, -2), bR))
    return torch.cat(((bp - rp)[..., 1:, :].flatten(-2), e_R[..., 1:, :].flatten(-2), e_R[..., 0, :]), -1)


def add_noise(self, o: torch.Tensor) -> torch.Tensor:
    if self.obs_noise is None:
        return o
    noise = (2 * torch.rand_like(o) - 1) * self.obs_noise
    if self.obs_noise_center is not None:
        noise = noise + self.obs_noise_center
    return o + noise


def invariant_state(mdp, inputs: ObservationContext) -> torch.Tensor:
    return invariant_features(inputs.state)


def joint_reference_error(mdp, inputs: ObservationContext) -> torch.Tensor:
    return mdp.motion.q[inputs.frame] - inputs.state[4]


def body_position_error(mdp, inputs: ObservationContext) -> torch.Tensor:
    """Tracked-body position error after aligning the reference heading and horizontal root position."""
    motion, frame = mdp.motion, inputs.frame
    p, R = inputs.state[:2]
    rp, rR = motion.root_p[frame], motion.root_R[frame]
    bp = mdp.kin.forward(*inputs.state)[0]
    dR = yaw_mat(mm3(R, rR.transpose(-1, -2)))
    anchor = torch.cat((p[..., :2], rp[..., 2:3]), -1)
    ref_bp = anchor.unsqueeze(-2) + mv3(dR.unsqueeze(-3), motion.body_p[frame] - rp.unsqueeze(-2))
    return mv3(inputs.inverse_heading.unsqueeze(-3), ref_bp - bp).flatten(-2)


def root_position_error(mdp, inputs: ObservationContext) -> torch.Tensor:
    return mv3(inputs.inverse_heading, mdp.motion.root_p[inputs.frame] - inputs.state[0])


def simulation_context(mdp, inputs: ObservationContext) -> torch.Tensor:
    return terrain.with_scan(inputs.state, inputs.xi)


def critic_features(self, S, f, xi) -> torch.Tensor:
    """Assemble critic state terms with a shared inverse heading."""
    inverse_heading = yaw_mat(S[1]).transpose(-1, -2)
    inputs = ObservationContext(S, f, xi, inverse_heading=inverse_heading)
    return torch.cat(tuple(func(self, inputs) for func in self.critic_functions), dim=-1)


REFERENCE_GOAL = "supermimic.envs.manager_env.mdp.observations.reference_goal"


def reference_frame_width(interface: str, joint_count: int) -> int:
    return SPARSE5_FRAME if interface == "sparse5" else 15 + 2 * joint_count


def reference_goal(motion, f: torch.Tensor, frames: torch.Tensor) -> torch.Tensor:
    """Build joint or sparse5 features in the current reference frame's heading."""
    if motion.interface == "sparse5":
        return reference_sparse5(motion, f, frames)
    inverse_heading = yaw_mat(motion.root_R[f]).transpose(-1, -2).unsqueeze(1)
    positions = mv3(inverse_heading, motion.root_p[frames] - motion.root_p[f].unsqueeze(1))
    orientations = mat_to_6d(mm3(inverse_heading, motion.root_R[frames]))
    features = torch.cat(
        (positions, orientations, motion.root_v_local[frames], motion.root_w_local[frames],
         motion.q[frames], motion.qd[frames] * 0.1),
        -1,
    )
    return features.reshape(f.shape[0], -1)


def reference_sparse5(motion, f: torch.Tensor, frames: torch.Tensor) -> torch.Tensor:
    """Sparse keypoint observations without requiring the sparse5 control interface."""
    inverse_heading = yaw_mat(motion.root_R[f]).transpose(-1, -2)[:, None, None]
    if motion.kp is None:
        indices = motion.keypoint_indices()
        if motion.lazy_fk:
            positions, orientations, *_ = motion.bodies(frames)
            point_p, point_R = positions[..., indices, :], orientations[..., indices, :, :]
        else:
            point_p = motion.body_p[frames.unsqueeze(-1), indices]
            point_R = motion.body_R[frames.unsqueeze(-1), indices]
    else:
        point_p, point_R = motion.kp_p[frames], motion.kp_R[frames]
    positions = mv3(inverse_heading, point_p - motion.root_p[f][:, None, None])
    orientations = mat_to_6d(mm3(inverse_heading, point_R))
    limbs = torch.cat((positions[:, :, 2:], orientations[:, :, 2:]), -1).flatten(-2)
    features = torch.cat((positions[:, :, 0], orientations[:, :, 0], orientations[:, :, 1], limbs), -1)
    return features.reshape(f.shape[0], -1)


def reference_term_path(path: str) -> str:
    return path.replace(":", ".", 1)


class ReferenceObservation:
    """An ordered set of terms sharing one reference window.

    Terms take motion, current frame indices and sampled frame indices.
    A state-dependent term takes the current robot state as its fourth argument.
    Custom terms declare the width contributed by each sample. Features are
    packed in time order, with configured term order within each sample.
    For state-dependent evaluation, frame indices and state tensors share a batch axis.
    """

    def __init__(self, config, interface, joint_count):
        self.window = ReferenceWindow(**config["window"])
        self.stride = reference_stride(self.window.interval)
        self.names = tuple(term["name"] for term in config["terms"])
        self.needs_state = tuple(term["requires_state"] for term in config["terms"])
        self.requires_state = any(self.needs_state)
        funcs, widths = [], []
        for term in config["terms"]:
            func = reference_term_path(term["func"])
            if func == REFERENCE_GOAL:
                funcs.append(reference_goal)
                per_sample = reference_frame_width(interface, joint_count)
            else:
                funcs.append(get_method(func))
                per_sample = term["frame_width"]
            widths.append(per_sample * self.window.count)
        self.functions = tuple(funcs)
        self.widths = tuple(widths)
        self.dim = sum(self.widths)

    @classmethod
    def from_args(cls, args, group, joint_count):
        return cls(reference_config(args, group), args.get("interface", "joint"), joint_count)

    def columns(self, names: tuple[str, ...]) -> tuple[int, ...]:
        """Return the columns for the requested terms, retaining time-major order."""
        if not names or len(names) != len(set(names)) or not set(names) <= set(self.names):
            raise ValueError(f"Invalid reference terms {names}. Available terms are {self.names}")
        slices = {}
        frame_width = 0
        for name, width in zip(self.names, self.widths, strict=True):
            width //= self.window.count
            slices[name] = range(frame_width, frame_width + width)
            frame_width += width
        return tuple(frame * frame_width + col for frame in range(self.window.count)
                     for name in names for col in slices[name])

    def _term(self, index, motion, f, frames, state=None):
        func = self.functions[index]
        if self.needs_state[index]:
            result = func(motion, f, frames, state)
        else:
            result = func(motion, f, frames)
        return result.reshape(*f.shape, self.widths[index])

    def prepare(self, motion, f):
        """Gather frames and compute terms that can be reused without live state."""
        frames = TrackingCommand.sample_reference_frames(motion, f, self.window.count, self.stride, self.window.start)
        batch_frames = frames.reshape(-1, self.window.count)
        static = tuple(
            None if needs_state else self._term(i, motion, f.flatten(), batch_frames).reshape(*f.shape, self.widths[i])
            for i, needs_state in enumerate(self.needs_state)
        )
        return frames, static

    def finish(self, motion, f, prepared, state=None):
        frames, static = prepared
        if self.requires_state and state is None:
            raise ValueError("Reference observation requires current robot state")
        values = tuple(self._term(i, motion, f, frames, state) if value is None else value
                       for i, value in enumerate(static))
        if not values:
            return motion.q.new_empty((*f.shape, 0))
        if len(values) == 1:
            return values[0]
        per_frame = [value.unflatten(-1, (self.window.count, -1)) for value in values]
        return torch.cat(per_frame, dim=-1).flatten(-2)

    def compute(self, motion, f, state=None):
        if not self.functions:
            return motion.q.new_empty((*f.shape, 0))
        return self.finish(motion, f, self.prepare(motion, f), state)


def reference_config(args, group):
    config = args["reference_observations"][group]
    terms = [{**term, "func": reference_term_path(term["func"])} for term in config["terms"]]
    return {**config, "terms": terms}


def validate_policy_layout(args, columns, tokenizer):
    """Check a checkpoint's resolved input widths when the metadata is present."""
    saved = args.get("observation_layout")
    if saved is None:
        return
    if saved["policy"]["columns"] != list(columns) or saved["policy"]["width"] != len(columns):
        raise ValueError("Checkpoint policy columns differ from the current observation layout")
    if saved["tokenizer"] != {"terms": list(tokenizer.names), "widths": list(tokenizer.widths), "width": tokenizer.dim}:
        raise ValueError("Checkpoint tokenizer layout differs from the current observation layout")
