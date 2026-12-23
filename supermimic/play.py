"""Interactive Viser and native MuJoCo playback for local checkpoints and evaluation recordings."""

import argparse
import os


def resolve_viewer(viewer, replay=False):
    if viewer == "auto":
        display = os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
        return "native" if display and not replay else "viser"
    return viewer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--ckpt", help="Local policy checkpoint (.pt), requires CUDA")
    source.add_argument("--traj", help="NPZ produced by evaluate --record")
    parser.add_argument("--viewer", choices=("auto", "native", "viser"), default="viser",
                        help="For live checkpoints auto selects native when a display is available")
    parser.add_argument("--robot", help="Robot preset (defaults to checkpoint robot or g1mj for replay)")
    parser.add_argument("--motion_dir", help="Override the live motion library")
    parser.add_argument("--encoder", default="reference")
    parser.add_argument("--clip", help="Initial motion name without .npz")
    parser.add_argument("--num-steps-rollout", "--num_steps_rollout", type=int,
                        help="Synchronize the world model every N steps (default 1000000)")
    parser.add_argument("--no-world-model", action="store_true", help="Only run the simulator and policy")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    viewer = resolve_viewer(args.viewer, replay=bool(args.traj))
    if args.traj and viewer == "native":
        parser.error("Native playback requires --ckpt. Use --viewer viser for --traj.")
    if args.num_steps_rollout is not None:
        if args.num_steps_rollout < 1 or args.traj or args.no_world_model:
            parser.error("--num-steps-rollout needs a positive horizon and live world-model playback")
    from supermimic.utils.viser_sources import Live, Recording

    if args.traj:
        if args.motion_dir or args.encoder != "reference":
            parser.error("--motion_dir and --encoder require --ckpt")
        from supermimic.envs.manager_env.robots.spec import get_robot
        data = Recording(args.traj, get_robot(args.robot or "g1mj"))
    else:
        data = Live(args.ckpt, args.robot, args.motion_dir, args.encoder,
                    horizon=args.num_steps_rollout or 1_000_000, world_model=not args.no_world_model)
        if args.num_steps_rollout and data.prediction is None:
            parser.error("This checkpoint has no world-model weights")
    if args.clip and args.clip not in data.names:
        parser.error(f"Unknown clip {args.clip!r}. First available clip: {data.names[0]}")
    if viewer == "native":
        from supermimic.utils.native_viewer import run_native
        run_native(data, args)
    else:
        from supermimic.utils.viser_viewer import serve
        serve(data, args)


if __name__ == "__main__":
    main()
