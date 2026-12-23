import argparse


ON = argparse.BooleanOptionalAction

parser = argparse.ArgumentParser()
parser.add_argument("--robot", type=str, default="g1mj", help="robot preset")
parser.add_argument("--motion_dir", type=str, default=None, help="defaults to the robot's motion directory")
parser.add_argument("--log_dir", type=str, default=None)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--resume", type=str, default=None, help="last.pt of a run to continue")
parser.add_argument("--init", type=str, default=None,
                    help="last.pt whose world model, policy and critic start this run (fine-tuning, e.g. on a few clips); "
                         "optimizers, learning-rate control and reset statistics start fresh")
parser.add_argument("--iterations", type=int, default=12000)
parser.add_argument("--ckpt_every", type=int, default=2000)
parser.add_argument("--ckpt_minutes", type=float, default=0.0, help="also checkpoint every n minutes of training wall-clock (full state: last.pt, for --resume)")
parser.add_argument("--max_hours", type=float, default=None, help="stop after this much training wall-clock")
parser.add_argument("--log_every", type=int, default=50)
parser.add_argument("--pipeline", action="store_true",
                    help="two GPUs: collection and the world model on cuda:0, the policy and critic update on cuda:1, "
                         "side by side; the policy update reads the replay buffer and world model of the previous iteration")
# ---- simulator, replay, imagination ----
parser.add_argument("--num_envs", type=int, default=4096)
parser.add_argument("--buffer_steps", type=int, default=1000)
parser.add_argument("--utd", type=float, default=0.4, help="updates per vectorized simulator step")
parser.add_argument("--warmup_steps", type=int, default=64, help="sim steps before any update")
parser.add_argument("--horizon", type=int, default=32)
parser.add_argument("--goal_frames", type=int, default=10)
parser.add_argument("--dt_future_ref_frames", type=float, default=0.02)
parser.add_argument("--hist", type=int, default=10)
parser.add_argument("--interface", type=str, default="joint", choices=("joint", "sparse5"),
                    help="reference interface of the policy (motion.INTERFACES): joint = root motion + joint positions / "
                         "velocities per goal frame; sparse5 = pelvis / head / wrist / ankle poses per goal frame and an "
                         "explicit keypoint-error block for the decoder")
parser.add_argument("--obs_err", type=str, default="none", choices=("none", "kp"),
                    help="joint interface: kp = sparse5's wrist / ankle / head error block against the current reference "
                         "frame as a decoder input (newest step only, as sparse5's); computed from the deployed inputs")
parser.add_argument("--wrist_kernel", type=float, default=0.5,
                    help="weight of an extra wrist position kernel in the tracking reward (0 = off)")
parser.add_argument("--wrist_std_mult", type=float, default=0.5,
                    help="--wrist_kernel: its std as this x the body position std (after --std_scale)")
parser.add_argument("--wrist_std", type=float, default=0.05,
                    help="--wrist_kernel: absolute std (m), independent of --std_scale (0 = --wrist_std_mult)")
parser.add_argument("--wrist_frame", choices=["world", "pelvis"], default="pelvis",
                    help="wrist kernels: world = against the root-re-anchored reference (leg / root errors count), "
                         "pelvis = wrist poses in the robot's / reference's own pelvis frame")
parser.add_argument("--wrist_ori_kernel", type=float, default=0.5,
                    help="weight of a wrist orientation kernel in the tracking reward (0 = off)")
parser.add_argument("--wrist_ori_std", type=float, default=0.3, help="--wrist_ori_kernel: its std (rad)")
parser.add_argument("--rate_ref", type=float, default=0.0,
                    help="penalty weight of the leg setpoint change beyond the reference's (RewardCfg.w_rate_ref; 0 = off)")
parser.add_argument("--foot_stance", type=float, default=0.0,
                    help="weight of the bounded foot rocking / slip reward in reference stance (RewardCfg.w_foot; 0 = off)")
parser.add_argument("--contact_floor", action="store_true",
                    help="contact reward: simulated contact against the clip's foot floor, not the fixed 4.5 cm")
parser.add_argument("--wrist_payload", type=float, default=2.0,
                    help="hidden payload randomization: up to this many kg at each wrist, once per env (0 = off)")
parser.add_argument("--payload_p0", type=float, default=0.25, help="--wrist_payload: share of envs without payload")
parser.add_argument("--dr_kp", type=str, default="", help="lo,hi: per-joint PD stiffness scale, once per env ('' = off)")
parser.add_argument("--dr_kd", type=str, default="", help="lo,hi: per-joint PD damping scale (with --dr_kp; '' = as --dr_kp)")
parser.add_argument("--dr_solref", type=str, default="0.01,0.03", help="lo,hi: contact solref time constant of the robot geoms, once per env ('' = off)")
parser.add_argument("--dr_dampratio", type=str, default="1,1", help="lo,hi: its damping ratio (with --dr_solref)")
parser.add_argument("--dr_armature", type=str, default="0.8,1.2", help="lo,hi: per-joint rotor armature scale, once per env ('' = off)")
parser.add_argument("--dr_damping", type=str, default="0.8,1.2", help="lo,hi: per-joint passive damping scale, once per env ('' = off)")
parser.add_argument("--dr_torsion", type=str, default="auto",
                    help="lo,hi: torsional friction (m) of the feet, once per env ('' = the MJCF's; auto = 0.002,0.02 "
                         "on RP1, whose MJCF gives the feet 0.2, off on G1, whose foot contacts have no torsion)")
parser.add_argument("--kp_skip", action=ON, default=False,
                    help="sparse5: reference-action skip on an estimated reference, a = kp2q(goal) / alpha + dec(...), "
                         "kp2q an MLP from the goal to q_ref(f+1) - q0 fit to the motion library before training, frozen")
parser.add_argument("--kp_hidden", type=str, default="1024,1024,512", help="--kp_skip: hidden widths of kp2q")
parser.add_argument("--kp_steps", type=int, default=20000, help="--kp_skip: Adam steps (batch 8192) of the kp2q fit")
parser.add_argument("--kp_aux", type=float, default=0.0,
                    help="sparse5: weight of an auxiliary loss on the policy, a linear head on the reference latent "
                         "predicting the goal frames' joint positions (rad, mean squared error)")
parser.add_argument("--gamma", type=float, default=0.99)
parser.add_argument("--lam", type=float, default=0.95)
parser.add_argument("--action_noise", type=float, default=0.0)
parser.add_argument("--act_lag", type=str, default="1,4",
                    help="min,max command lag in physics substeps (5 ms), drawn per control step and env in training "
                         "(0,0 = off); without it the policy amplifies the latency of a topic-based deployment stack")
parser.add_argument("--amp", type=str, default="bf16", choices=["none", "bf16"], help="autocast dtype for MLP matmuls")
# ---- reward and resets ----
parser.add_argument("--std_scale", type=float, default=0.35,
                    help="training reward only: scale of the body / root position and orientation kernel widths "
                         "(evaluation keeps SuperMimic's reward)")
parser.add_argument("--contact_reward", type=float, default=0.25,
                    help="weight of the contact-matching / anti-slip reward term in imagination (evaluation reward unchanged)")
parser.add_argument("--fail_reset", type=float, default=0.3,
                    help="share of resets sampled one bin before recent termination points (anti-forgetting of hard clips)")
parser.add_argument("--div_k", type=int, default=24,
                    help="reset sampling: the uniform share by motion diversity, k-means clusters of the bins' motion "
                         "features with mass ~ (bins in the cluster)^--div_tau (0 = by duration)")
parser.add_argument("--div_tau", type=float, default=0.0)
# ---- adaptive clip allocation (off by default)
parser.add_argument("--reset_alloc", type=str, default="none", choices=("none", "lp"),
                    help="lp: a share --alloc_lambda of the reset distribution follows the cluster allocation of spot.Cover "
                         "(the deficit of each motion cluster x its --motion_prior score)")
parser.add_argument("--start_alloc", type=str, default="none", choices=("none", "lp"),
                    help="lp: imagination starts re-weighted to the reset shares (target share / data share per group)")
parser.add_argument("--alloc_lambda", type=float, default=0.5)
parser.add_argument("--alloc_last", type=int, default=0, choices=(0, 1),
                    help="1: the adaptive share is mixed in after the release distribution and --fail_reset instead of "
                         "replacing its return-prioritized part")
parser.add_argument("--alloc_seg", type=int, default=16, help="allocation groups: clip segments of at most this many bins")
parser.add_argument("--motion_prior", type=str, default="",
                    help="per-clip motion features (tools/motion_prior.py): feasibility and root angular speed of each clip")
parser.add_argument("--cover_clusters", type=int, default=128, help="k-means clusters of the clips (allocation units)")
parser.add_argument("--cover_m", type=int, default=8, help="clusters sharing the adaptive share")
parser.add_argument("--cover_cap", type=float, default=0.2, help="cap per cluster, share of the adaptive part")
parser.add_argument("--cover_maint", type=float, default=0.5, help="kept share, times the decaying peak share")
parser.add_argument("--cover_decay", type=float, default=0.995, help="peak share decay per period (250 iterations)")
parser.add_argument("--cover_win", type=int, default=3000,
                    help="a cluster that held share this many iterations without beating the library's progress loses it")
parser.add_argument("--cover_start", type=int, default=0, help="first allocation")
parser.add_argument("--cover_prior", type=int, default=1, choices=(0, 1),
                    help="1 = feasible x angular-speed score of --motion_prior, 0 = feasible only")
# ---- long-training stability (all off by default)
parser.add_argument("--v_clip", type=float, default=10.0,
                    help="clip of the critic's value to [-c, c] wherever it is used (bootstrap, GAE targets, critic loss, "
                         "SIL baseline): no gradient beyond the largest return; 0 = off (the largest return is 0.1 / (1 - gamma) = 10)")
parser.add_argument("--v_clip_raw", action=ON, default=True,
                    help="with --v_clip, as official SuperMimic: the GAE targets are computed from the unclipped value "
                         "and then clipped, and the critic loss is on the unclipped output, so an output beyond the "
                         "clip is still pulled back (the bootstrap and the other uses stay clipped)")
parser.add_argument("--wm_guard", type=float, default=5.0,
                    help="skip a world-model update whose loss exceeds this x its running mean (0 = off)")
parser.add_argument("--v_guard", type=float, default=5.0,
                    help="skip a critic minibatch step whose loss exceeds this x its running mean (0 = off)")
parser.add_argument("--ckpt_at", type=str, default="",
                    help="comma-separated iterations with an extra policy checkpoint (evaluation along a long run)")
parser.add_argument("--ref_enc", type=str, default="mlp", choices=("mlp", "xattn"),
                    help="motion encoder: mlp = enc(goal); xattn = dynamics-conditioned cross-attention, a causal "
                         "Transformer over the observation history queries the goal frames (RGMT)")
parser.add_argument("--xattn_dim", type=int, default=128)
parser.add_argument("--xattn_heads", type=int, default=4)
# ---- world model ----
parser.add_argument("--wm_hidden", type=str, default="1024,1024,1024", help="world-model MLP widths")
parser.add_argument("--wm_structured", action=ON, default=True,
                    help="semi-implicit world model: velocity increments + position corrections on top of the trapezoidal drift")
parser.add_argument("--wm_mirror", type=float, default=0.5,
                    help="share of each world-model batch replaced by its left-right mirror image (physical symmetry; 0 = off)")
parser.add_argument("--wm_window", type=int, default=8)
parser.add_argument("--wm_batches", type=int, default=5)
parser.add_argument("--wm_batch", type=int, default=2048)
parser.add_argument("--wm_opt", type=str, default="muon", choices=["adam", "muon"],
                    help="world-model optimizer: muon = Muon on the hidden weight matrices of the MLP, Adam elsewhere")
parser.add_argument("--wm_only_iters", type=int, default=0, help="world-model-only iterations at the start")
# ---- policy ----
parser.add_argument("--enc_hidden", type=str, default="2048,1024,512,256", help="motion-encoder MLP widths")
parser.add_argument("--dec_hidden", type=str, default="2048,1024,512,256", help="shared-decoder MLP widths")
parser.add_argument("--pi_ref_skip", action=ON, default=False,
                    help="reference-action skip connection, a = (q_ref(f+1) - q0) / alpha + network output")
parser.add_argument("--pi_batch", type=int, default=2048)
parser.add_argument("--pi_opt", type=str, default="muon", choices=["adam", "muon"],
                    help="policy optimizer: muon = Muon (Jordan et al. 2024) on the weight matrices of the encoder and "
                         "decoder at Adam's update RMS (same lr), Adam on vectors")
parser.add_argument("--pi_muon_io", action=ON, default=True,
                    help="--pi_opt muon on the first and last Linear of the policy MLPs too (else Adam there)")
parser.add_argument("--muon_wd", type=float, default=0.1,
                    help="decoupled weight decay on Muon groups (torch.optim.Muon default; 0 disables)")
parser.add_argument("--pi_beta1", type=float, default=0.9, help="Adam beta1 of the policy")
parser.add_argument("--pi_clip_value", type=float, default=0.1, help="element-wise policy gradient clip after the norm clip (<= 0: off)")
parser.add_argument("--pi_ema", type=float, default=0.995,
                    help="Polyak average of the policy weights (decay per update); checkpoints store the average as 'pi'")
parser.add_argument("--sil", type=float, default=1.0,
                    help="weight of self-imitation at the imagination starts: regress the policy action onto the "
                         "recorded (noisy) action where its recorded return G exceeds V(s_0), weighted by the advantage "
                         "(0 = off)")
parser.add_argument("--sil_wmax", type=float, default=5.0, help="--sil: cap of the advantage weight (mean |A| units)")
# ---- critic ----
parser.add_argument("--critic_epochs", type=int, default=5)
parser.add_argument("--critic_minibatches", type=int, default=4)
parser.add_argument("--v_gcons", type=float, default=0.5,
                    help="critic: weight of the value-gradient consistency loss, grad_s V(S_k) fit to the BPTT gradient of "
                         "the imagined return from S_k (k = 1..H-1, per-coordinate one-step-change scales; 0 = off)")
parser.add_argument("--gc_den_floor", type=float, default=0.0,
                    help="--v_gcons: after --gc_den_ref_it, floor of the relative error's denominator (the mean squared "
                         "target gradient) at this fraction of its average before (0 = off): once the policy has converged "
                         "the targets shrink and the relative error weighs their noise ever more")
parser.add_argument("--gc_den_ref_it", type=int, default=12000,
                    help="--gc_den_floor: iterations over which the reference denominator is averaged (then frozen)")
parser.add_argument("--v_gcons_n", type=int, default=4096, help="--v_gcons: states per critic minibatch")
parser.add_argument("--v_gcons_epochs", type=int, default=1, help="--v_gcons: in the minibatches of the first this many epochs")
# ---- learning rates ----
parser.add_argument("--lr", type=float, default=4e-4)
parser.add_argument("--lr_decay_iters", type=int, default=250_000, help="cosine decay of every learning rate")
parser.add_argument("--pi_lr_mult", type=float, default=4.0,
                    help="policy learning rate = --lr x this (world model and critic keep --lr)")
parser.add_argument("--lr_decay_ret", type=float, default=0.75,
                    help="progress-triggered decay of --pi_lr_mult (0 = off): once the logged training return (ep_ret_norm) "
                         "reaches this, the policy LR multiplier ramps linearly to 1 over --lr_decay_len iterations")
parser.add_argument("--lr_decay_len", type=int, default=300)
parser.add_argument("--lr_decay_by", type=int, default=1400,
                    help="with --lr_decay_ret: start the decay at this iteration at the latest, also if the training return "
                         "has not reached --lr_decay_ret (0 = no deadline)")
parser.add_argument("--terrain", action="store_true",
                    help="static box terrain of the clips (<motion_dir>/terrain.json, supermimic.envs.manager_env.mdp.terrain): placed in the "
                         "simulator, seen by the world model and critic as a height scan (not by the policy); built by "
                         "supermimic.data_process.terrain_infer when missing, which also moves the clips failing its check out of the library")
parser.add_argument("--terrain_soft", type=float, default=0.0,
                    help="edge width (m) of the boxes in the height scan (sigmoid edges: gradients of the scan in x, y "
                         "and heading through the world model); 0: hard edges. Contacts and rewards use the hard boxes")
parser.add_argument("--grip", action="store_true",
                    help="virtual squeeze-held object between the hands (supermimic.envs.manager_env.mdp.grip): hold flag in the observation, "
                         "object in xi, slip / drop rewards in the simulator and imagination, load estimator in the policy")
parser.add_argument("--grip_share", type=float, default=0.4, help="--grip: share of the episodes in which holds start")
parser.add_argument("--grip_p_on", type=float, default=0.1, help="--grip: hold start probability per step at eligible frames")
parser.add_argument("--grip_seed", type=float, default=0.3,
                    help="--grip: share of the resets moved just before a random eligible frame (in hold mode)")
parser.add_argument("--grip_mass", type=str, default="0.2,6.0", help="--grip: object mass range (kg)")
parser.add_argument("--grip_mu", type=str, default="0.4,1.0", help="--grip: palm friction range")
parser.add_argument("--grip_need_mu", type=float, default=0.5,
                    help="--grip: squeeze targets for a friction of at most this (0: the true one)")
parser.add_argument("--grip_w", type=str, default="3,1,2,0.5,1,1",
                    help="--grip: reward weights of slip speed, slide, drop, over-squeeze, palm gap, short squeeze "
                         "(grip.GripCfg)")
parser.add_argument("--grip_est", type=float, default=1.0, help="--grip: weight of the load estimator's regression loss")
parser.add_argument("--term_height", type=float, default=0.25)
parser.add_argument("--term_tilt", type=float, default=0.8)
parser.add_argument("--body_pos_std", type=float, default=None)
parser.add_argument("--w_body_pos", type=float, default=None)
parser.add_argument("--body_ori_std", type=float, default=None)
parser.add_argument("--w_body_ori", type=float, default=None)
parser.add_argument("--body_linvel_std", type=float, default=None)
parser.add_argument("--w_body_linvel", type=float, default=None)
parser.add_argument("--body_angvel_std", type=float, default=None)
parser.add_argument("--w_body_angvel", type=float, default=None)
parser.add_argument("--root_pos_std", type=float, default=None)
parser.add_argument("--w_root_pos", type=float, default=None)
parser.add_argument("--root_ori_std", type=float, default=None)
parser.add_argument("--w_root_ori", type=float, default=None)
parser.add_argument("--w_action_rate", type=float, default=None)
parser.add_argument("--w_joint_limit", type=float, default=None)
parser.add_argument("--soft_limit_factor", type=float, default=None)
parser.add_argument("--friction_range", type=str, default=None)
parser.add_argument("--com_range", type=str, default=None)
parser.add_argument("--reset_pos", type=str, default=None)
parser.add_argument("--reset_rot", type=str, default=None)
parser.add_argument("--reset_lin_vel", type=str, default=None)
parser.add_argument("--reset_ang_vel", type=str, default=None)
parser.add_argument("--joint_offset_half_range", type=float, default=None)
parser.add_argument("--reset_joint_pos", type=float, default=None)
parser.add_argument("--reset_joint_vel", type=float, default=None)
parser.add_argument("--term_height_soft_width", type=float, default=None)
parser.add_argument("--term_tilt_soft_width", type=float, default=None)
parser.add_argument("--soft_termination_mode", choices=("independent", "normalized_max"), default="independent")
parser.add_argument("--termination_softness", type=float, default=0.05)
parser.add_argument("--max_episode_steps", type=int, default=500)
