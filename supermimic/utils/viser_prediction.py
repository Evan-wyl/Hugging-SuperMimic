"""Closed-loop world-model branch for interactive checkpoint evaluation."""

import torch

from supermimic.models.networks import WorldModel
from supermimic.utils.timing import CONTROL_DT


def load_world_model(checkpoint, robot, env):
    args = checkpoint["args"]
    params = dict(args.get("network_architecture", {}).get("world_model", {}))
    if params:
        target = params.pop("_target_", "supermimic.models.networks.WorldModel")
        if target != "supermimic.models.networks.WorldModel":
            raise ValueError(f"Unsupported dynamics {target}. Use --no-world-model for policy playback.")
    else:
        params = dict(hidden=[int(x) for x in args["wm_hidden"].split(",")],
                      structured=args.get("wm_structured", False))
    lag = int(args.get("act_lag", "0,0").split(",")[1])
    model = WorldModel(num_j=robot.num_joints, xi_dim=env.layout.dim, dt=CONTROL_DT,
                       use_prev_action=robot.has_action_delay or lag > 0, **params)
    model.load_state_dict(checkpoint["wm"])
    return model.eval().to(env.device)


class Prediction:
    def __init__(self, model, horizon):
        self.model = model
        self.horizon = horizon
        self.reset()

    def reset(self):
        self.state = None
        self.steps = 0
        self.history = None
        self.previous = None

    @torch.no_grad()
    def advance(self, env, policy, reference, encoder, simulation, history):
        # Display the incoming prediction at time t, even at a sync boundary.
        # Resync only the inputs to the next transition (t -> t+1).
        current = self.state if self.state is not None else simulation
        age = self.steps
        if self.state is None or self.steps >= self.horizon:
            self.state = simulation
            self.previous = env.a_prev
            self.history = history
            self.steps = 0
        else:
            obs = env.mdp.obs(self.state, self.previous, env.xi, env.f)
            self.history = torch.cat((self.history[:, 1:], obs.unsqueeze(1)), 1)
        goal = reference.compute(env.motion, env.f, self.state)
        action = policy(self.history, goal, encoder=encoder)
        self.state = self.model.step(self.state, action, self.previous, env.layout.normalize(env.xi))
        self.previous = action
        self.steps += 1
        return current, age
