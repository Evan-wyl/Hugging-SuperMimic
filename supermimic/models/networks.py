"""World model, policy (motion encoder + shared decoder), and critic (SuperMimic paper Table A.4)."""

from __future__ import annotations

import torch
import torch.nn as nn

from supermimic.envs.manager_env.mdp import terrain as terrain
from supermimic.envs.manager_env.mdp.observations import inv_dim, invariant_features
from supermimic.utils.rotations import mm3, mv3, so3_exp, yaw_mat


DEFAULT_DECODER_TARGET = "supermimic.models.networks.mlp"


def mlp(inp: int, hidden: list[int], out: int, act=nn.ELU, layer_norm: bool = False) -> nn.Sequential:
    layers, d = [], inp
    for h in hidden:
        layers.append(nn.Linear(d, h))
        if layer_norm:
            layers.append(nn.LayerNorm(h))
        layers.append(act())
        d = h
    layers.append(nn.Linear(d, out))
    return nn.Sequential(*layers)


_ACTIVATIONS = {"ELU": nn.ELU, "ReLU": nn.ReLU, "SiLU": nn.SiLU, "Tanh": nn.Tanh, "GELU": nn.GELU}


def resolve_dimension(spec, dimensions):
    return sum(dimensions[size] if isinstance(size, str) else size for size in spec)


def check_dimensions(config, dimensions, input_dim, output_dim):
    actual = (resolve_dimension(config["input_dim"], dimensions),
              resolve_dimension(config["output_dim"], dimensions))
    if actual != (input_dim, output_dim):
        raise ValueError(f"Network dimensions {actual} do not match runtime dimensions {(input_dim, output_dim)}")


def configured_mlp(config, dimensions, input_dim, output_dim, factory=mlp):
    check_dimensions(config, dimensions, input_dim, output_dim)
    layers = config["layer_config"]
    if layers["type"] != "MLP":
        raise ValueError(f"Expected an MLP layer configuration, got {layers['type']}")
    activation = _ACTIVATIONS[layers["activation"]]
    kwargs = {"act": activation} if activation is not nn.ELU else {}
    if layers.get("layer_norm", False):
        kwargs["layer_norm"] = True
    return factory(input_dim, list(layers["hidden_dims"]), output_dim, **kwargs)


class FrozenMLP(nn.Module):
    """A trained ELU MLP with its input standardization, held as buffers: no optimizer, EMA or --pi_opt grouping of the
    module that owns it touches it, and it is saved and exported with that module's state_dict."""

    def __init__(self, inp: int, hidden: list[int], out: int):
        super().__init__()
        dims = [inp, *hidden, out]
        self.n = len(dims) - 1
        for i, (a, b) in enumerate(zip(dims[:-1], dims[1:])):
            self.register_buffer(f"w{i}", torch.zeros(b, a))
            self.register_buffer(f"b{i}", torch.zeros(b))
        self.register_buffer("mu", torch.zeros(inp))
        self.register_buffer("sd", torch.ones(inp))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - self.mu) / self.sd
        for i in range(self.n):
            x = nn.functional.linear(x, getattr(self, f"w{i}"), getattr(self, f"b{i}"))
            if i < self.n - 1:
                x = nn.functional.elu(x)
        return x

    @torch.no_grad()
    def load_from(self, net: nn.Sequential, mu: torch.Tensor, sd: torch.Tensor) -> None:
        """Copy the Linear layers of ``mlp(inp, hidden, out)`` (trained on (x - mu) / sd)."""
        lin = [m for m in net if isinstance(m, nn.Linear)]
        assert len(lin) == self.n
        for i, m in enumerate(lin):
            getattr(self, f"w{i}").copy_(m.weight)
            getattr(self, f"b{i}").copy_(m.bias)
        self.mu.copy_(mu), self.sd.copy_(sd)


class RunningNorm(nn.Module):
    """Running mean/std normalizer; updated from data without gradients, frozen after ``max_count``."""

    def __init__(self, dim: int, max_count: float = 2e8, eps: float = 1e-2, enabled: bool = True):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.zeros(()))
        self.max_count, self.eps, self.enabled = max_count, eps, enabled

    # InstantTrack: when true, the freeze test runs on the GPU (torch.where) instead of a host-side `if`
    no_sync: bool = False

    @torch.no_grad()
    def update(self, x: torch.Tensor):
        if not self.enabled:
            return
        x = x.reshape(-1, x.shape[-1]).float()
        if not RunningNorm.no_sync and self.count >= self.max_count:
            return
        n = x.shape[0]
        m, v = x.mean(0), x.var(0, unbiased=False)
        tot = self.count + n
        delta = m - self.mean
        mean = self.mean + delta * n / tot
        var = (self.var * self.count + v * n + delta**2 * self.count * n / tot) / tot
        if RunningNorm.no_sync:
            live = self.count < self.max_count
            self.mean.copy_(torch.where(live, mean, self.mean))
            self.var.copy_(torch.where(live, var, self.var))
            self.count.copy_(torch.where(live, tot, self.count))
        else:
            self.mean.copy_(mean)
            self.var = var
            self.count = tot

    def forward(self, x):
        if not self.enabled:
            return x
        return (x - self.mean) / torch.sqrt(self.var + self.eps**2)

    def std(self):
        return torch.sqrt(self.var + self.eps**2)


# bf16 autocast for MLP matmuls only (state integration, FK, rewards stay fp32)
AMP_DTYPE: torch.dtype | None = None


def run_mlp(net: nn.Module, x: torch.Tensor) -> torch.Tensor:
    if AMP_DTYPE is None:
        return net(x)
    with torch.autocast("cuda", dtype=AMP_DTYPE):
        return net(x).float()


class WorldModel(nn.Module):
    """Deterministic dynamics s_{t+1} = f(s_t, a_t, xi) predicting frame-local state increments.

    With ``use_prev_action`` the model also sees a_{t-1}: delayed actuators still track the previous
    action's target during the first physics steps of a control step.
    """

    def __init__(self, num_j: int, xi_dim: int, use_prev_action: bool = False, hidden=(2048, 2048, 2048),
                 contact_modes: bool = False, structured: bool = False, dt: float = 0.02, module_config_dict=None):  # fmt: skip
        """``contact_modes`` (InstantTrack): the last layer predicts the two feet's next-step ground contact
        and one increment head per contact mode (flight, left, right, double support); the increment is the
        mixture of the heads weighted by the predicted mode probabilities, so each head stays smooth within
        its mode instead of one MLP smoothing across touch-down and lift-off."""
        super().__init__()
        self.num_j = num_j
        self.use_prev_action = use_prev_action
        self.contact_modes = contact_modes
        # ``structured`` = semi-implicit integration (positions follow the predicted velocities,
        # the net predicts velocity increments plus small position corrections)
        self.structured, self.dt = structured, dt
        self.in_dim = inv_dim(num_j) + num_j * (2 if use_prev_action else 1) + xi_dim
        if terrain.enabled:
            self.in_dim += terrain.SCAN_DIM - terrain.XI_DIM
        self.out_dim = 3 + 3 + 3 + 3 + num_j + num_j
        n_out = 4 * self.out_dim + 2 if contact_modes else self.out_dim
        if module_config_dict is None:
            self.net = mlp(self.in_dim, list(hidden), n_out, act=nn.SiLU, layer_norm=True)
        else:
            dimensions = {"dynamics_input": self.in_dim, "dynamics_output": n_out}
            self.net = configured_mlp(module_config_dict, dimensions, self.in_dim, n_out)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.in_norm = RunningNorm(self.in_dim)
        self.out_norm = RunningNorm(self.out_dim, eps=1e-4)
        # scale of the plain frame-local increments, used to normalize the training loss (equal to out_norm
        # unless ``structured`` changes what the network outputs)
        self.inc_norm = RunningNorm(self.out_dim, eps=1e-4)

    def inputs(self, S, a, a_prev, xi_n):
        xi_n = terrain.with_scan(S, xi_n)
        if self.use_prev_action:
            return torch.cat((invariant_features(S), a, a_prev, xi_n), -1)
        return torch.cat((invariant_features(S), a, xi_n), -1)

    # weight of the new velocity in the position drift: n semi-implicit substeps with a linearly changing
    # velocity give sum_k k/n / n = (n + 1) / (2 n); n = 4 substeps -> 0.625 (measured residual std of the
    # joint-position increment: 16 % with 0.5, 11 % with 0.625, 17 % with 1.0)
    DRIFT_W = 0.625

    def _drift(self, S, v1, w1, qd1):
        """Semi-implicit position update implied by the old and new velocities, in the frames of the
        increments: yaw frame for the root position, body frame for the rotation vector."""
        p, R, v, w, q, qd = S
        H = yaw_mat(R)
        a, b = self.dt * (1 - self.DRIFT_W), self.dt * self.DRIFT_W
        return (mv3(H.transpose(-1, -2), a * v + b * v1), mv3(R.transpose(-1, -2), a * w + b * w1), a * qd + b * qd1)

    def targets(self, S, S1):
        """Regression targets of the network: the frame-local increments, or with ``structured`` the
        velocity increments plus the position corrections on top of the semi-implicit drift."""
        inc = self.increments(S, S1)
        if not self.structured:
            return inc
        J = self.num_j
        dp, dth, dv, dw, dq, dqd = inc.split((3, 3, 3, 3, J, J), -1)
        gp, gth, gq = self._drift(S, S1[2], S1[3], S1[5])
        return torch.cat((dp - gp, dth - gth, dv, dw, dq - gq, dqd), -1)

    @staticmethod
    def increments(S, S1):
        """Frame-local increments from S to S1."""
        from supermimic.utils.rotations import so3_log

        p, R, v, w, q, qd = S
        p1, R1, v1, w1, q1, qd1 = S1
        H = yaw_mat(R)
        Rt = R.transpose(-1, -2)
        return torch.cat(
            (
                mv3(H.transpose(-1, -2), p1 - p),
                so3_log(mm3(Rt, R1)),
                mv3(Rt, v1 - v),
                mv3(Rt, w1 - w),
                q1 - q,
                qd1 - qd,
            ),
            -1,
        )

    def step(self, S, a, a_prev, xi_n):
        return self.step_c(S, a, a_prev, xi_n)[0]

    def step_c(self, S, a, a_prev, xi_n):
        """Next state and next-step foot-contact logits (B, 2), or None without ``contact_modes``."""
        p, R, v, w, q, qd = S
        y = run_mlp(self.net, self.in_norm(self.inputs(S, a, a_prev, xi_n)))
        logits = None
        if self.contact_modes:
            logits = y[..., -2:]
            cl, cr = torch.sigmoid(logits).unbind(-1)
            mode_w = torch.stack(((1 - cl) * (1 - cr), cl * (1 - cr), (1 - cl) * cr, cl * cr), -1)
            y = (y[..., :-2].unflatten(-1, (4, self.out_dim)) * mode_w.unsqueeze(-1)).sum(-2)
        return self.integrate(S, y * self.out_norm.std() + self.out_norm.mean), logits

    def integrate(self, S, d):
        """Next state from the denormalized network output ``d`` (the layout of ``targets``)."""
        p, R, v, w, q, qd = S
        H = yaw_mat(R)
        dp, dth, dv, dw, dq, dqd = d.split((3, 3, 3, 3, self.num_j, self.num_j), -1)
        v1 = v + mv3(R, dv)
        w1 = w + mv3(R, dw)
        qd1 = qd + dqd
        if self.structured:
            gp, gth, gq = self._drift(S, v1, w1, qd1)
            dp, dth, dq = dp + gp, dth + gth, dq + gq
        p1 = p + mv3(H, dp)
        R1 = mm3(R, so3_exp(dth))
        return (p1, R1, v1, w1, q + dq, qd1)

    @staticmethod
    def state_error(S_hat, S):
        """Frame-local state error components (same layout as ``targets``)."""
        from supermimic.utils.rotations import so3_log

        p, R, v, w, q, qd = S
        ph, Rh, vh, wh, qh, qdh = S_hat
        H = yaw_mat(R)
        Rt = R.transpose(-1, -2)
        return torch.cat(
            (
                mv3(H.transpose(-1, -2), ph - p),
                so3_log(mm3(Rt, Rh)),
                mv3(Rt, vh - v),
                mv3(Rt, wh - w),
                qh - q,
                qdh - qd,
            ),
            -1,
        )


class _MHA(nn.Module):
    """Multi-head attention from Linear projections (Muon sees them as matrices) and scaled_dot_product_attention."""

    def __init__(self, d: int, heads: int):
        super().__init__()
        self.h = heads
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))

    def forward(self, x, y, causal: bool = False):
        B, n, d = x.shape
        sp = lambda t: t.view(B, -1, self.h, d // self.h).transpose(1, 2)  # noqa: E731
        out = nn.functional.scaled_dot_product_attention(sp(self.q(x)), sp(self.k(y)), sp(self.v(y)), is_causal=causal)
        return self.o(out.transpose(1, 2).reshape(B, n, d))


def _sinusoid(n: int, d: int) -> torch.Tensor:
    pos = torch.arange(n, dtype=torch.float32).unsqueeze(1)
    i = torch.arange(0, d, 2, dtype=torch.float32)
    ang = pos / 10000 ** (i / d)
    return torch.stack((ang.sin(), ang.cos()), -1).flatten(1)


class XAttnEncoder(nn.Module):
    """RGMT's dynamics-conditioned command encoder: a causal Transformer block over the (normalized) observation history
    gives the dynamics embedding h_t (its newest token); the query MLP(h_t) attends to the goal frames' tokens (MLP +
    sinusoidal position) in one pre-LN cross-attention block; u_t = LN(...) in R^d."""

    def __init__(self, obs_dim: int, frame_dim: int, K: int, hist: int, d: int = 128, heads: int = 4, act=nn.SiLU):
        super().__init__()
        self.K = K
        self.obs_in = mlp(obs_dim, [d], d, act=act)
        self.register_buffer("pos_h", _sinusoid(hist, d))
        self.ln_h1, self.sa, self.ln_h2, self.ff_h = nn.LayerNorm(d), _MHA(d, heads), nn.LayerNorm(d), mlp(d, [2 * d], d, act=act)
        self.q_mlp = mlp(d, [d], d, act=act)
        self.cmd = mlp(frame_dim, [d], d, act=act)
        self.register_buffer("pos_c", _sinusoid(K, d))
        self.ln_q, self.xa, self.ln_s, self.ff = nn.LayerNorm(d), _MHA(d, heads), nn.LayerNorm(d), mlp(d, [2 * d], d, act=act)
        self.ln_out = nn.LayerNorm(d)

    def forward(self, o_n: torch.Tensor, g_n: torch.Tensor) -> torch.Tensor:
        x = self.obs_in(o_n) + self.pos_h
        x = x + self.sa(self.ln_h1(x), self.ln_h1(x), causal=True)
        x = x + self.ff_h(self.ln_h2(x))
        q = self.q_mlp(x[:, -1:])  # (B, 1, d)
        Z = self.cmd(g_n.unflatten(-1, (self.K, -1))) + self.pos_c
        s = q + self.xa(self.ln_q(q), Z)
        s = s + self.ff(self.ln_s(s))
        return self.ln_out(s).squeeze(1)


class Policy(nn.Module):
    """a = dec(enc(g), o_{t-9:t}); deterministic, latent z in R^32 bounded by tanh. ``ref_enc`` = "xattn": the latent is
    XAttnEncoder(o_{t-9:t}, g) in R^xattn_dim instead (it depends on the state, so ``encode`` does not exist).

    ``ref_skip`` = (offset, q0, alpha) (--pi_ref_skip): reference-action skip connection,
    a = (q_ref(f+1) - q0) / alpha + dec(...), with q_ref(f+1) read from the raw (unnormalized) goal vector at
    ``offset``; the network only learns the correction to tracking the reference with the PD controller.

    ``obs_err`` > 0 (--interface sparse5): the last obs_err entries of every observation are the keypoint error block
    (mdp.MDP.kp_err); the reference encoder does not see it and the decoder gets it of the newest step only.

    ``kp_skip`` = (alpha, hidden) (--kp_skip, sparse5): the reference-action skip with an estimated reference,
    a = kp2q(g) / alpha + dec(...), kp2q a FrozenMLP from the raw goal to q_ref(f+1) - q0, fit to the motion library
    before training. ``kp_aux`` > 0 (--kp_aux): a linear head ``aux`` on the reference latent (``latent``) with that
    many outputs, the auxiliary prediction of the goal frames' joint positions.

    ``grip_est`` > 0 (--grip): a load estimator ``est`` on the observation history (without the keypoint-error block)
    with that many outputs (grip.EST, supervised by the trainer); the decoder gets its output, detached."""

    def __init__(self, obs_dim: int, goal_dim: int, act_dim: int, hist: int = 10, z_dim: int = 32,
                 enc_hidden=(2048, 1024, 512, 256), dec_hidden=(2048, 1024, 512, 256), ref_skip=None,
                 ref_enc: str = "mlp", goal_frames: int = 10, xattn_dim: int = 128, xattn_heads: int = 4,
                 obs_err: int = 0, kp_skip=None, kp_aux: int = 0, grip_est: int = 0, encoder_factory=None, decoder_factory=None, architecture=None, history_lengths=None):  # fmt: skip
        super().__init__()
        self.hist, self.obs_err = hist, obs_err
        base = obs_dim - obs_err
        history_mask, history_indices = None, None
        history_width = base * hist
        if history_lengths is not None:
            if len(history_lengths) != base or any(not 1 <= length <= hist for length in history_lengths):
                raise ValueError("Policy history lengths must match observation channels and the history window")
            if any(length != hist for length in history_lengths):
                age = torch.arange(hist, 0, -1).unsqueeze(-1)
                history_mask = age <= torch.tensor(history_lengths)
                history_indices = history_mask.flatten().nonzero(as_tuple=True)[0]
                history_width = history_indices.numel()
        self.register_buffer("history_mask", history_mask, persistent=False)
        self.register_buffer("history_indices", history_indices, persistent=False)
        self.est = mlp(history_width, [512, 256], grip_est) if grip_est else None
        self.ref_off = None
        if ref_skip is not None:
            self.ref_off = ref_skip[0]
            self.register_buffer("ref_q0", torch.tensor(ref_skip[1], dtype=torch.float32))
            self.register_buffer("ref_alpha", torch.tensor(ref_skip[2], dtype=torch.float32))
        self.xattn = ref_enc == "xattn"
        actor = architecture["actor"] if architecture is not None else None
        tokenizer = architecture["tokenizer"]["module_config_dict"] if architecture is not None else None
        if actor is not None:
            backbone = actor["backbone"]["module_config_dict"]
            check_dimensions(backbone, {"actor_obs": obs_dim * hist, "tokenizer_obs": goal_dim,
                                        "robot_action_dim": act_dim}, obs_dim * hist + goal_dim, act_dim)
            z_dim = backbone["latent_dim"]
        if self.xattn:
            if actor is not None and z_dim != xattn_dim:
                raise ValueError("Actor latent width must match the attention encoder output")
            z_dim = xattn_dim
            frame_dim = goal_dim // goal_frames
            encoder_kwargs = {}
            if tokenizer is not None:
                layers = tokenizer["layer_config"]
                if layers["type"] != "CrossAttention":
                    raise ValueError(f"Expected CrossAttention, got {layers['type']}")
                dimensions = {"proprio_frame": base, "reference_frame": frame_dim, "latent_dim": z_dim}
                check_dimensions(tokenizer, dimensions, base + frame_dim, z_dim)
                activation = _ACTIVATIONS[layers["activation"]]
                if activation is not nn.SiLU:
                    encoder_kwargs["act"] = activation
            self.enc = (encoder_factory or XAttnEncoder)(
                base, frame_dim, goal_frames, hist, xattn_dim, xattn_heads, **encoder_kwargs
            )
        elif tokenizer is None:
            self.enc = (encoder_factory or mlp)(goal_dim, list(enc_hidden), z_dim)
        else:
            self.enc = configured_mlp(tokenizer, {"tokenizer_obs": goal_dim, "latent_dim": z_dim},
                                      goal_dim, z_dim, encoder_factory or mlp)
        policy_features = history_width + obs_err + grip_est
        if actor is None:
            self.dec = (decoder_factory or mlp)(z_dim + policy_features, list(dec_hidden), act_dim)
        else:
            dimensions = {"latent_dim": z_dim, "policy_features": policy_features, "robot_action_dim": act_dim}
            decoder = actor["decoders"]["dyn"]["params"]["module_config_dict"]
            self.dec = configured_mlp(decoder, dimensions, z_dim + policy_features, act_dim, decoder_factory or mlp)
        with torch.no_grad():
            self.dec[-1].weight.mul_(0.01)
            self.dec[-1].bias.zero_()
        normalize = actor is None or actor["running_mean_std"]
        self.obs_norm = RunningNorm(obs_dim, enabled=normalize)
        self.goal_norm = RunningNorm(goal_dim, enabled=normalize)
        self.kp2q = None
        if kp_skip is not None:
            self.kp2q = FrozenMLP(goal_dim, list(kp_skip[1]), act_dim)
            self.register_buffer("kp_alpha", torch.tensor(kp_skip[0], dtype=torch.float32))
        self.aux = nn.Linear(z_dim, kp_aux) if kp_aux else None

    def forward(self, obs_hist: torch.Tensor, goal: torch.Tensor, z: torch.Tensor | None = None) -> torch.Tensor:
        """obs_hist: (B, hist, obs_dim) noisy observations, newest last. ``z`` (optional) is
        ``encode(goal)`` computed beforehand."""
        o_n = self.obs_norm(obs_hist)
        errors = ()
        if self.obs_err:
            errors = (o_n[..., -1, -self.obs_err :],)
            o_n = o_n[..., : -self.obs_err]
        history = self._history_features(o_n)
        estimate = (run_mlp(self.est, history).detach(),) if self.est is not None else ()
        if self.xattn:
            z = self._attend_history(o_n, goal)
        elif z is None:
            z = self.encode(goal)
        a = run_mlp(self.dec, torch.cat((z, history, *errors, *estimate), -1))
        if self.ref_off is not None:
            q_ref = goal[..., self.ref_off : self.ref_off + a.shape[-1]]
            a = a + (q_ref - self.ref_q0) / self.ref_alpha
        if self.kp2q is not None:
            a = a + self.kp2q(goal) / self.kp_alpha
        return a

    def estimate(self, obs_hist: torch.Tensor) -> torch.Tensor:
        """The load estimator's output (grip.EST) on obs_hist (B, hist, obs_dim)."""
        o_n = self.obs_norm(obs_hist)
        if self.obs_err:
            o_n = o_n[..., : -self.obs_err]
        return run_mlp(self.est, self._history_features(o_n))

    def latent(self, obs_hist: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        """The reference latent the decoder gets (``encode(goal)``, or the cross-attention output on obs_hist)."""
        if not self.xattn:
            return self.encode(goal)
        o_n = self.obs_norm(obs_hist)
        if self.obs_err:
            o_n = o_n[..., : -self.obs_err]
        return self._attend_history(o_n, goal)

    def _history_features(self, obs_hist: torch.Tensor) -> torch.Tensor:
        features = obs_hist.flatten(-2)
        if self.history_indices is not None:
            features = features.index_select(-1, self.history_indices)
        return features

    def _attend_history(self, obs_hist: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        if self.history_mask is not None:
            obs_hist = obs_hist.masked_fill(~self.history_mask, 0)
        return run_mlp(lambda x: self.enc(x, self.goal_norm(goal)), obs_hist)

    def encode(self, goal: torch.Tensor) -> torch.Tensor:
        """Motion latent z from the goal features (reference only, independent of the robot state)."""
        return torch.tanh(run_mlp(self.enc, self.goal_norm(goal)))


# Switches of the development code that this release does not have, with their "off" value. Run arguments (args.json,
# the "args" of a checkpoint) of that code still carry them; at the off value they are ignored, any other value
# describes a run that this code cannot rebuild or continue.
PRUNED_OFF = {
    "actor_lam": 1.0, "grad_decay": 1.0, "anchored": False, "demo_replay": False,
    "imag_action_noise": 0.0, "wm_prio": 0.0, "imag_prio": 0.0, "critic_alive": False, "critic_prior": False,
    "critic_grad": 0.0, "critic_ema": 0.0, "lookahead_k": 0, "wm_batches_early": 0, "wm_foot_weight": 0.0,
    "bc_sharp_weight": 0.0, "pi_grad_batch": 0, "no_critic": False, "wm_imag_ema": 0.0, "anchor_coef": 0.0,
    "boot_coef": 1.0, "grad_clip_step": 0.0, "det_frac": 0.0, "wm_load": None, "wm_freeze": False, "wm_ready": 0.0,
    # experiments of the BlinkMimic / PartyMimic development that the final recipe does not use
    "eprobe_share": 0.0, "act_cot_clip": 0.0, "action_target": None, "real_v": 0.0, "real_td": 0.0, "sil_multi": False,
    "samp_fix": False, "fail_fix": False, "bin_debias": False, "start_recent": 0.0, "wide_mix": 0.0, "critic_ens": 1,
    "vgrad_w": 1.0, "v_smooth": 0.0, "rise_focus": 0.0, "rise_relax": 0.0, "wm_ground_w": 0.0, "bin_fix": True,
    "flight_relax": 0.0, "feas_relax": 0.0, "cmd_noise": 0.0, "fall_share": 0.0, "pace_hard": None, "contact_trunc": False,
    "mpc_teacher": 0.0, "state_gnorm": 0, "critic_hidden": "256,128", "v_hi": 0.0, "v_target": 0.0, "v_huber": 0.0,
    "grip_general": 0, "grip_hold": 1, "grip_est_in": 1,
    # these also change the networks (inputs or architecture)
    "wm_pd": False, "pi_arch": "mlp", "pi_fourier": None, "pi_goal_feet": False, "wm_contact": 0.0, "heading": "x",
    "goal_offsets": "", "id_ff": 0.0, "safe_frames": False,
}  # fmt: skip
PRUNED_NET = ("wm_pd", "pi_arch", "pi_fourier", "pi_goal_feet", "wm_contact", "heading", "goal_offsets", "id_ff",
              "safe_frames")  # fmt: skip


def check_pruned(a_: dict, nets_only: bool = False, what: str = "this run") -> None:
    """Raise if the run arguments ``a_`` use a removed switch. ``nets_only``: only the switches that change the
    networks (enough to rebuild and evaluate a policy / world model); otherwise also every removed training switch
    (for tools that recompute the training objective)."""
    keys = PRUNED_NET if nets_only else PRUNED_OFF
    bad = {k: a_[k] for k in keys if k in a_ and a_[k] != PRUNED_OFF[k] and not (PRUNED_OFF[k] is None and not a_[k])}
    if bad:
        raise ValueError(f"{what} uses switches that this code does not have: {bad}")


def policy_kwargs(a_: dict, robot) -> dict:
    """Policy keyword arguments of a run with the training arguments ``a_``."""
    check_pruned(a_, nets_only=True)
    kw = {"ref_skip": policy_ref_skip(a_, robot)}
    architecture = a_.get("network_architecture")
    if architecture is not None:
        kw["architecture"] = architecture
    if a_.get("decoder_target") or a_.get("encoder_target"):
        from hydra.utils import get_method

        for name in ("decoder", "encoder"):
            target = a_.get(f"{name}_target")
            if target:
                kw[f"{name}_factory"] = get_method(target)
    if a_.get("ref_enc", "mlp") != "mlp":
        kw.update(ref_enc=a_["ref_enc"], goal_frames=a_["goal_frames"], xattn_dim=a_.get("xattn_dim", 128),
                  xattn_heads=a_.get("xattn_heads", 4))
    if a_.get("interface", "joint") != "joint" or a_.get("obs_err", "none") != "none":
        from supermimic.envs.manager_env.mdp.observations import obs_err_dim

        kw["obs_err"] = obs_err_dim(a_.get("interface", "joint"), a_.get("obs_err", "none"))
    history = a_.get("policy_history_lengths")
    if history is not None:
        from supermimic.envs.manager_env.mdp.observations import POLICY_TERMS, policy_term_widths

        terms = a_.get("observation_terms", {}).get("policy", POLICY_TERMS)
        widths = policy_term_widths(robot.num_joints, a_.get("interface", "joint"),
                                   a_.get("obs_err", "none"), hold_width=int(bool(a_.get("grip"))))
        kw["history_lengths"] = [
            history[name] for name in terms if name != "keypoint_error" and widths[name]
            for _ in range(widths[name])
        ]
    if a_.get("kp_skip", False):
        kw["kp_skip"] = (robot.action_scale_list(), tuple(int(x) for x in a_["kp_hidden"].split(",")))
    if a_.get("kp_aux", 0.0) > 0:
        kw["kp_aux"] = a_["goal_frames"] * len(robot.default_joint_pos_list())
    if a_.get("grip", False):
        from supermimic.envs.manager_env.mdp.grip import EST_DIM

        kw["grip_est"] = EST_DIM
    return kw


def policy_ref_skip(a_: dict, robot):
    """Policy(ref_skip=...) argument of a run with the training arguments ``a_`` (None without --pi_ref_skip, and with
    --interface sparse5, whose goal has no joint positions: the action base is the default pose q0)."""
    if not a_.get("pi_ref_skip", False) or a_.get("interface", "joint") != "joint":
        return None
    from supermimic.utils.motion import GOAL_Q_OFFSET

    return (GOAL_Q_OFFSET, robot.default_joint_pos_list(), robot.action_scale_list())


class Critic(nn.Module):
    def __init__(self, in_dim: int, architecture=None, backbone_factory=mlp):
        super().__init__()
        if architecture is None:
            self.net = mlp(in_dim, [256, 128], 1)
            self.norm = RunningNorm(in_dim)
        else:
            config = architecture["backbone"]["module_config_dict"]
            self.net = configured_mlp(config, {"critic_obs": in_dim}, in_dim, 1, backbone_factory)
            self.norm = RunningNorm(in_dim, enabled=architecture["running_mean_std"])

    def forward(self, x):
        return run_mlp(self.net, self.norm(x)).squeeze(-1)
