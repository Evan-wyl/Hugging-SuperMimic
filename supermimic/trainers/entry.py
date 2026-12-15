"""Run the migrated training loop with Hydra-constructed components."""

from pathlib import Path
import runpy

from hydra.utils import get_method, instantiate
from omegaconf import DictConfig, OmegaConf


def build_component(config, *args, **kwargs):
    """Construct a configured target with the runtime arguments for its constructor."""
    return get_method(config._target_)(*args, **kwargs)


def require_policy_architecture(arguments):
    """Read the configured architecture used by current SuperMimic checkpoints."""
    architecture = arguments.get("network_architecture") or {}
    backbone = architecture.get("actor", {}).get("backbone", {})
    if "encoders" not in backbone or "decoders" not in backbone:
        raise ValueError("Expected a SuperMimic checkpoint with actor.backbone.encoders and decoders")
    return architecture


def build_policy(arguments, robot, obs_dim, goal_dim):
    """Build the same policy for training, checkpoint evaluation, and export."""
    from supermimic.models.networks import policy_kwargs

    architecture = require_policy_architecture(arguments)
    actor = architecture["actor"]
    backbone = actor["backbone"]
    kwargs = policy_kwargs(arguments, robot)
    inputs = {name: tuple(spec["inputs"]) for name, spec in backbone["encoders"].items() if "inputs" in spec}
    kin = backbone["decoders"].get("kin")
    if inputs or kin is not None:
        from supermimic.envs.manager_env.mdp.observations import ReferenceObservation

        reference = ReferenceObservation.from_args(arguments, "tokenizer", robot.num_joints)
        kwargs["encoder_columns"] = {name: reference.columns(terms) for name, terms in inputs.items()}
        if kin is not None:
            kwargs["kinematic_columns"] = reference.columns(tuple(kin["outputs"]))
    constructor = resolve_term(actor["_target_"])
    return constructor(obs_dim, goal_dim, robot.num_joints, hist=arguments["hist"], architecture=architecture, **kwargs)


def configured_terms(group):
    return {name: term for name, term in group.items() if isinstance(term, DictConfig)}


def resolve_term(path):
    return get_method(path.replace(":", ".", 1))


def term_functions(group):
    functions = {}
    for name, term in configured_terms(group).items():
        if term.get("func") is not None:
            func = resolve_term(term.func)
            functions[name] = instantiate(term, func=func).func if "_target_" in term else func
    return functions


def build_action_group(config):
    """Build the configured joint-position action group."""
    term = config.joint_position
    joint_position = instantiate(term, func=resolve_term(term.func))
    return resolve_term(config._target_)(joint_position=joint_position)


def build_command_group(config):
    """Build the configured motion command group."""
    term = config.motion
    motion = instantiate(term, func=resolve_term(term.func))
    return resolve_term(config._target_)(motion=motion)


def build_observation_group(group, config):
    """Build a typed observation group while retaining the term order from Hydra."""
    from supermimic.envs.manager_env.mdp.observations import (
        PolicyCfg, PrivilegedCfg, ReferenceObservationTermCfg, TokenizerCfg,
        default_observation_function, observation_term_names,
    )

    default = {"policy": PolicyCfg, "critic": PrivilegedCfg, "tokenizer": TokenizerCfg}[group]
    constructor = resolve_term(config["_target_"]) if "_target_" in config else default
    if not issubclass(constructor, default):
        raise ValueError(f"{group} observations require a {default.__name__} configuration")

    declared = observation_term_names(constructor)
    terms = {}
    for name, term in configured_terms(config).items():
        is_reference = group == "tokenizer" or (group == "critic" and name == "reference_goal")
        target = term.get("_target_", "mjlab.managers.ObservationTermCfg")
        if is_reference and target == "mjlab.managers.ObservationTermCfg":
            target = "supermimic.envs.manager_env.mdp.observations.ReferenceObservationTermCfg"
        if term.get("func") is not None:
            func = resolve_term(term.func)
        elif not is_reference and name in declared:
            func = default_observation_function(name)
        else:
            raise ValueError(f"{group}.{name} requires an observation function")
        terms[name] = instantiate(term, _target_=target, func=func)
        if is_reference and not isinstance(terms[name], ReferenceObservationTermCfg):
            raise ValueError(f"{group}.{name} requires a ReferenceObservationTermCfg")

    settings = {name: value for name, value in config.items() if not name.startswith("_") and name not in terms}
    if group == "policy" and "enable_corruption" in settings and type(settings["enable_corruption"]) is not bool:
        raise ValueError("policy.enable_corruption must be a boolean")
    undeclared = terms.keys() - set(declared)
    if group != "tokenizer" and undeclared:
        raise ValueError(f"Unknown {group} observation terms: {', '.join(sorted(undeclared))}")
    return constructor(terms=terms, **settings, **{name: term for name, term in terms.items() if name in declared})


def load_policy_observation_group(run_dir, policy_terms):
    """Read the policy terms from the training recipe saved beside the checkpoint."""
    config = Path(run_dir) / "config.yaml"
    if not config.is_file():
        return None
    policy = build_observation_group("policy", OmegaConf.load(config).manager_env.observations.policy)
    if tuple(policy.terms) != tuple(policy_terms):
        raise ValueError("Saved policy configuration and checkpoint use different term orders")
    return policy


def train_baseline(args, recipe) -> None:
    runpy.run_module(
        "supermimic.trainers._baseline",
        init_globals={"args": args, "recipe": recipe},
        alter_sys=True,
    )
