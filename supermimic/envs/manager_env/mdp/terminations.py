"""Motion tracking failure predicates and their differentiable counterparts."""

import torch


def root_height_error(motion, S, f):
    return (motion.root_p[f][..., 2] - S[0][..., 2]).abs()


def root_tilt_error(motion, S, f):
    return (motion.root_R[f][..., 2, 2] - S[1][..., 2, 2]).abs()


DEFAULT_FUNCTIONS = {"root_height": root_height_error, "root_tilt": root_tilt_error}


def reference_errors(mdp, S, f):
    return (mdp.termination_functions["root_height"](mdp.motion, S, f),
            mdp.termination_functions["root_tilt"](mdp.motion, S, f))


def exceeded_root_height(mdp, S, f) -> torch.Tensor:
    """Flag batches whose reference-relative root height exceeds the limit."""
    error = mdp.termination_functions["root_height"](mdp.motion, S, f)
    return error > mdp.cfg.term_height


def exceeded_root_tilt(mdp, S, f) -> torch.Tensor:
    """Flag batches whose reference-relative root tilt exceeds the limit."""
    error = mdp.termination_functions["root_tilt"](mdp.motion, S, f)
    return error > mdp.cfg.term_tilt


def termination(self, S, f) -> torch.Tensor:
    return exceeded_root_height(self, S, f) | exceeded_root_tilt(self, S, f)


def soft_termination(self, S, f, tz: float | None = None, tt: float | None = None) -> torch.Tensor:
    """Differentiable termination probability for imagined rollouts."""
    e_z, e_tilt = reference_errors(self, S, f)
    if self.cfg.soft_termination_mode == "normalized_max":
        normalized_error = torch.maximum(e_z / self.cfg.term_height, e_tilt / self.cfg.term_tilt)
        return torch.sigmoid((normalized_error - 1.0) / self.cfg.termination_softness)
    if self.cfg.soft_termination_mode != "independent":
        raise ValueError(f"Unknown soft termination mode: {self.cfg.soft_termination_mode}")
    tz = self.cfg.term_height_soft_width if tz is None else tz
    tt = self.cfg.term_tilt_soft_width if tt is None else tt
    alive = (1 - torch.sigmoid((e_z - self.cfg.term_height) / tz)) * (1 - torch.sigmoid((e_tilt - self.cfg.term_tilt) / tt))
    return 1 - alive



def timeout(motion, previous_frame, next_frame, episode_step, max_episode_steps):
    """Truncation at the clip boundary or the configured episode time limit."""
    clip_end = motion.clip_end[motion.clip_id[previous_frame]]
    return (next_frame >= clip_end) | (episode_step + 1 >= max_episode_steps)
