"""Translate Hydra recipes to the flat PartyMimic training and checkpoint arguments."""

from __future__ import annotations

import argparse
import math

from omegaconf import DictConfig, ListConfig, OmegaConf

from supermimic.trainers.arguments import parser
from supermimic.trainers.entry import build_observation_group, configured_terms
from supermimic.envs.manager_env.mdp.observations import (
    REFERENCE_GOAL, ReferenceWindow, default_observation_function, reference_term_path, validate_terms,
)


EVENT_VECTOR_FIELDS = {"friction_range", "com_range", "reset_pos", "reset_rot", "reset_lin_vel", "reset_ang_vel"}


# Preserve the checkpoint argument format while the runtime moves to grouped configs.
_FIELD_NAMES = {
    "algo.config.world_model.params.structured": "wm_structured",
    "algo.config.world_model_update.mirror_fraction": "wm_mirror",
    "algo.config.world_model_update.window": "wm_window",
    "algo.config.world_model_update.batches": "wm_batches",
    "algo.config.world_model_update.batch_size": "wm_batch",
    "algo.config.world_model_update.optimizer": "wm_opt",
    "algo.config.world_model_update.model_only_iters": "wm_only_iters",
    "algo.config.world_model_update.loss_guard": "wm_guard",
    "manager_env.config.terrain_type": "terrain",
    "manager_env.config.terrain_scan.soft_edge_width": "terrain_soft",
    "manager_env.robot.name": "robot",
    "manager_env.terminations.soft.mode": "soft_termination_mode",
    "manager_env.commands.motion.num_future_frames": "goal_frames",
    "algo.config.imagination.start_sampler": "start_alloc",
}
_RUNTIME_FIELDS = {
    "trainer",
    "sampling",
    "manager_env.mdp",
    "num_envs",
    "actor_prop_history_length",
    "actor_actions_history_length",
    "manager_env.observations.policy.history_length",
    "manager_env.observations.policy.enable_corruption",
    "algo.config.actor.backbone",
    "algo.config.aux_losses.kinematic_reconstruction",
    "algo.config.aux_losses.latent_alignment",
    "algo.config.actor.running_mean_std",
    "algo.config.critic.backbone",
    "algo.config.critic.running_mean_std",
    "algo.config.world_model.params.module_config_dict",
}
_OBSERVATION_GROUPS = {
    f"manager_env.observations.{group}" for group in ("policy", "critic", "tokenizer")
}
_SPEC_FIELDS = {
    "base_dir",
    "project_name",
    "exp_base",
    "exp_var",
    "experiment_name",
    "timestamp",
    "manager_env.observations.tokenizer.interface",
    *(f"manager_env.observations.{group}.{key}" for group in ("tokenizer", "critic")
      for key in ("num_future_frames", "dt_future_ref_frames", "first_future_frame")),
    "manager_env.commands.motion.first_future_frame",
}


# A term removed from a recipe uses the neutral value of the underlying PartyMimic component.
_OMITTED_TERMS = {
    "rewards": {
        "body_position": {"body_pos_std": 0.3, "w_body_pos": 0.0},
        "body_orientation": {"body_ori_std": 0.4, "w_body_ori": 0.0},
        "body_linear_velocity": {"body_linvel_std": 1.0, "w_body_linvel": 0.0},
        "body_angular_velocity": {"body_angvel_std": 3.14, "w_body_angvel": 0.0},
        "root_position": {"root_pos_std": 0.3, "w_root_pos": 0.0},
        "root_orientation": {"root_ori_std": 0.4, "w_root_ori": 0.0},
        "wrist_tracking": {"wrist_kernel": 0.0, "wrist_std_mult": 0.5, "wrist_std": 0.05,
                           "wrist_frame": "pelvis", "wrist_ori_kernel": 0.0, "wrist_ori_std": 0.3},
        "reference_action_rate": ("rate_ref",),
        "foot_stance": ("foot_stance",),
        "foot_contact": {"contact_floor": False, "contact_reward": 0.0},
        "action_rate": {"w_action_rate": 0.0},
        "joint_limits": {"w_joint_limit": 0.0, "soft_limit_factor": 0.9},
    },
    "events": {
        "physics_material": {"friction_range": "1,1"},
        "joint_encoder_offset": {"joint_offset_half_range": 0.0},
        "base_com": {"com_range": "0,0,0,0,0,0"},
        "reset_state": {"reset_pos": "0,0,0", "reset_rot": "0,0,0", "reset_lin_vel": "0,0,0",
                        "reset_ang_vel": "0,0,0", "reset_joint_pos": 0.0, "reset_joint_vel": 0.0},
        "wrist_payload": {"wrist_payload": 0.0, "payload_p0": 0.25},
        "actuator_gains": ("dr_kp", "dr_kd"),
        "contact_solver": {"dr_solref": "", "dr_dampratio": "1,1"},
        "joint_dynamics": {"dr_armature": "", "dr_damping": ""},
        "foot_torsion": {"dr_torsion": ""},
        "grasp": ("grip", "grip_share", "grip_p_on", "grip_seed", "grip_mass", "grip_mu",
                  "grip_need_mu", "grip_w"),
    },
}


def omitted_term_settings(environment, defaults):
    settings = {"std_scale": defaults["std_scale"]}
    for group, terms in _OMITTED_TERMS.items():
        configured = configured_terms(environment[group])
        for name, fields in terms.items():
            if name not in configured:
                settings.update(fields if isinstance(fields, dict) else {key: defaults[key] for key in fields})
    return settings


# Legacy checkpoint argument names for the configured reward weights and kernel widths.
_REWARD_WEIGHT_KEYS = {
    "action_rate": "w_action_rate",
    "body_angular_velocity": "w_body_angvel",
    "body_linear_velocity": "w_body_linvel",
    "body_orientation": "w_body_ori",
    "body_position": "w_body_pos",
    "foot_contact": "contact_reward",
    "foot_stance": "foot_stance",
    "joint_limits": "w_joint_limit",
    "reference_action_rate": "rate_ref",
    "root_orientation": "w_root_ori",
    "root_position": "w_root_pos",
}
_REWARD_STD_KEYS = {
    "body_angular_velocity": "body_angvel_std",
    "body_linear_velocity": "body_linvel_std",
    "body_orientation": "body_ori_std",
    "body_position": "body_pos_std",
    "root_orientation": "root_ori_std",
    "root_position": "root_pos_std",
}


def _fields(config, prefix=""):
    for name, value in config.items():
        if name.startswith("_") or name == "func":
            continue
        key = f"{prefix}.{name}" if prefix else name
        if key in _RUNTIME_FIELDS:
            continue
        if prefix in _OBSERVATION_GROUPS and isinstance(value, DictConfig):
            continue
        if prefix == "manager_env.rewards" and isinstance(value, (DictConfig, dict)):
            params = dict(value.get("params", {}))
            if "std" in params:
                params[_REWARD_STD_KEYS[name]] = params.pop("std")
            if value.get("weight") is not None:
                params[_REWARD_WEIGHT_KEYS[name]] = value.weight
            yield from _fields(params, key)
        elif isinstance(value, (DictConfig, dict)):
            yield from _fields(value, key)
        else:
            yield key, value


def trainer_arguments(config: DictConfig) -> argparse.Namespace:
    """Validate the recipe and retain the flat argument format of existing checkpoints."""
    environment = config.manager_env
    motion = environment.commands.motion
    observations = environment.observations
    groups = {name: build_observation_group(name, observations[name]) for name in ("policy", "critic", "tokenizer")}
    window = ReferenceWindow(motion.num_future_frames, motion.dt_future_ref_frames, motion.get("first_future_frame", 1))
    tokenizer = groups["tokenizer"]
    tokenizer_window = ReferenceWindow(
        tokenizer.num_future_frames,
        tokenizer.dt_future_ref_frames if "dt_future_ref_frames" in observations.tokenizer else window.interval,
        tokenizer.first_future_frame if "first_future_frame" in observations.tokenizer else window.start,
    )
    if tokenizer.interface != motion.interface or tokenizer_window != window:
        raise ValueError("Tokenizer reference window and interface must match the motion command")
    critic = groups["critic"]
    critic_window = ReferenceWindow(
        critic.num_future_frames if "num_future_frames" in observations.critic else window.count,
        critic.dt_future_ref_frames if "dt_future_ref_frames" in observations.critic else window.interval,
        critic.first_future_frame if "first_future_frame" in observations.critic else window.start,
    )

    observation_terms = {}
    reference_observations = {}
    for group, observation_group in groups.items():
        terms = observation_group.terms
        names = list(terms)
        if group != "tokenizer":
            validate_terms(group, tuple(names))
        elif not names:
            raise ValueError("Tokenizer requires at least one reference term")
        observation_terms[group] = names

        references = []
        for name, term in terms.items():
            if group == "policy" or (group == "critic" and name != "reference_goal"):
                if term.func is not default_observation_function(name):
                    raise ValueError(f"{group}.{name} must use its supported observation function")
                continue
            func = reference_term_path(observations[group][name].func)
            requires_state = term.requires_state
            if type(requires_state) is not bool:
                raise ValueError(f"{group}.{name}.requires_state must be a boolean")
            item = {"name": name, "func": func, "requires_state": requires_state}
            if func != REFERENCE_GOAL:
                width = term.frame_width
                if type(width) is not int or width < 1:
                    raise ValueError(f"{group}.{name}.frame_width must be a positive integer")
                item["frame_width"] = width
            elif requires_state:
                raise ValueError("The reference_goal term uses reference frames only")
            if group == "critic" and requires_state:
                raise ValueError("Critic reference terms must use reference frames only")
            references.append(item)
        if group in ("critic", "tokenizer"):
            reference_observations[group] = {
                "window": vars(critic_window if group == "critic" else tokenizer_window),
                "terms": references,
            }

    policy = groups["policy"]
    fallback = (policy.history_length if "history_length" in observations.policy
                else config.get("actor_prop_history_length", parser.get_default("hist")))
    history = {}
    for name, term in policy.terms.items():
        length = (term.history_length if "history_length" in observations.policy[name]
                  else 1 if name == "keypoint_error" else fallback)
        if type(length) is not int or length < 1:
            raise ValueError(f"Policy {name}.history_length must be a positive integer")
        if name == "keypoint_error" and length != 1:
            raise ValueError("Policy keypoint_error uses the newest frame only")
        if name != "keypoint_error":
            history[name] = length
    history_length = max(history.values(), default=1)

    defaults = vars(parser.parse_args([]))
    model = config.algo.config
    backbone = model.actor.backbone
    encoder = backbone.encoders.reference
    decoder = backbone.decoders.dyn.params
    encoder_layers = encoder.module_config_dict.layer_config
    fields = dict(_fields(config))
    fields.update(
        hist=history_length,
        ref_enc=encoder.ref_enc,
        enc_hidden=encoder_layers.get("hidden_dims", defaults["enc_hidden"]),
        dec_hidden=decoder.module_config_dict.layer_config.hidden_dims,
        wm_hidden=model.world_model.params.module_config_dict.layer_config.hidden_dims,
        xattn_dim=(encoder.module_config_dict.output_dim[0] if encoder.ref_enc == "xattn"
                   else defaults["xattn_dim"]),
        xattn_heads=encoder_layers.get("heads", defaults["xattn_heads"]),
    )
    arguments = {}
    cli = []
    for field, value in fields.items():
        if field in _SPEC_FIELDS:
            continue
        name = _FIELD_NAMES.get(field, field.rsplit(".", 1)[-1])
        if name not in defaults or name in arguments:
            raise ValueError(f"Unexpected or duplicate training parameter: {field}")
        if field == "manager_env.config.terrain_type":
            if value not in ("plane", "clip_boxes"):
                raise ValueError(f"{field} must be plane or clip_boxes")
            value = value == "clip_boxes"
        if name in EVENT_VECTOR_FIELDS and isinstance(value, (tuple, list, ListConfig)):
            if any(not isinstance(item, (int, float)) or isinstance(item, bool) for item in value):
                raise ValueError(f"{field} must contain numbers")
            value = ",".join(str(item) for item in value)
        if name in ("dec_hidden", "enc_hidden", "kp_hidden", "wm_hidden") and isinstance(value, ListConfig):
            if not value or any(type(width) is not int for width in value):
                raise ValueError(f"{field} must contain at least one integer width")
            value = ",".join(str(width) for width in value)
        arguments[name] = value
        if value is None and defaults[name] is None:
            continue
        if isinstance(defaults[name], bool):
            if not isinstance(value, bool):
                raise ValueError(f"{field} must be true or false")
            if value:
                cli.append(f"--{name}")
            elif defaults[name]:
                cli.append(f"--no-{name}")
        elif isinstance(value, (str, int, float)) and not isinstance(value, bool):
            cli.append(f"--{name}={value}")
        else:
            raise ValueError(f"Invalid value for {field}: {value!r}")

    omitted = omitted_term_settings(environment, defaults)
    # Saved recipes without the soft group use the original per-term widths.
    if "soft" not in environment.terminations:
        omitted["soft_termination_mode"] = defaults["soft_termination_mode"]
    if arguments.get("soft_termination_mode", "independent") == "independent":
        omitted["termination_softness"] = defaults["termination_softness"]
    aux = configured_terms(config.algo.config.aux_losses)
    for term, neutral in {
        "keypoint_reconstruction": {"kp_aux": 0.0},
        "grasp_estimation": {"grip_est": 0.0},
        "self_imitation": {"sil": 0.0, "sil_wmax": defaults["sil_wmax"]},
        "value_gradient_consistency": {
            "v_gcons": 0.0, **{key: defaults[key] for key in ("gc_den_floor", "gc_den_ref_it", "v_gcons_n", "v_gcons_epochs")}
        },
    }.items():
        if term not in aux:
            omitted.update(neutral)
    missing = defaults.keys() - arguments.keys() - omitted.keys()
    if missing:
        raise ValueError(f"Missing training parameters: {', '.join(sorted(missing))}")

    args = parser.parse_args(cli)
    vars(args).update({key: val for key, val in omitted.items() if key not in arguments})
    args.observation_terms = observation_terms
    args.reference_observations = reference_observations
    args.first_future_frame = window.start
    tokenizer_terms = reference_observations["tokenizer"]["terms"]
    if args.interface == "joint" and args.pi_ref_skip and (
        len(tokenizer_terms) != 1 or tokenizer_terms[0]["func"] != REFERENCE_GOAL
    ):
        raise ValueError("The joint reference-action residual requires a single reference_goal term")
    if any(length != history_length for length in history.values()):
        args.policy_history_lengths = history
    for name in ("actor", "critic"):
        if type(model[name].running_mean_std) is not bool:
            raise ValueError(f"algo.config.{name}.running_mean_std must be true or false")
    args.network_architecture = {
        name: OmegaConf.to_container(model[name], resolve=True)
        for name in ("actor", "critic")
    }
    args.network_architecture["world_model"] = OmegaConf.to_container(model.world_model.params, resolve=True)

    soft_fields = (("term_height", "term_tilt", "termination_softness")
                   if args.soft_termination_mode == "normalized_max"
                   else ("term_height_soft_width", "term_tilt_soft_width"))
    for name in ("std_scale", "body_pos_std", "body_ori_std", "body_linvel_std", "body_angvel_std",
                 "root_pos_std", "root_ori_std", *soft_fields):
        value = getattr(args, name)
        if value is None or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    if args.max_episode_steps < 1:
        raise ValueError("max_episode_steps must be positive")
    if args.init and args.resume:
        raise ValueError("Choose either run.init or run.resume")
    if args.interface != "sparse5" and (args.kp_skip or args.kp_aux > 0):
        raise ValueError("kp_skip and kp_aux require the sparse5 motion interface")
    return args
