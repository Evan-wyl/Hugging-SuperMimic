"""Viser scene and playback controls. Only the serving thread touches the simulator."""

from pathlib import Path
from queue import Empty, SimpleQueue
import time

import mujoco
from mjviser.conversions import merge_geoms
import numpy as np
import viser

from supermimic.utils.timing import CONTROL_DT


class Scene:
    def __init__(self, server, robot, world_model=False):
        self.server = server
        self.model = m = mujoco.MjModel.from_xml_path(str(robot.mjcf_path))
        if m.nq != robot.num_joints + 7 or [m.joint(i).name for i in range(1, m.njnt)] != list(robot.joint_names):
            raise ValueError("Robot MJCF joint order differs from the policy")
        self.data = {name: mujoco.MjData(m) for name in ("Simulation", "Reference")}
        if world_model:
            self.data["World Model"] = mujoco.MjData(m)
        self.layers = {name: server.scene.add_frame("/" + name, show_axes=False) for name in self.data}
        # TrackingSim's mjlab plane is fixed at world z=0, also for recorded poses.
        # Match mjviser's plane scale and fading.
        self.ground = server.scene.add_grid(
            "/Ground", plane="xy", position=(0.0, 0.0, 0.0), infinite_grid=True,
            cell_size=0.5, section_size=1.0, fade_distance=50.0,
            # plane_color=(172, 192, 211),
            plane_opacity=0.4, shadow_opacity=0.2,
        )
        self.meshes = []
        for body in range(1, m.nbody):
            ids = np.flatnonzero((m.geom_bodyid == body) & (m.geom_group < 3) & (m.geom_rgba[:, 3] > 0))
            if not len(ids):
                continue
            mesh = merge_geoms(m, ids.tolist())
            solid = server.scene.add_mesh_trimesh(f"/Simulation/{body}", mesh)
            ghost = server.scene.add_mesh_simple(f"/Reference/{body}", mesh.vertices, mesh.faces,
                                                 color=(44, 150, 255), opacity=0.35, cast_shadow=False)
            handles = {"Simulation": solid, "Reference": ghost}
            if world_model:
                handles["World Model"] = server.scene.add_mesh_simple(
                    f"/World Model/{body}", mesh.vertices, mesh.faces,
                    color=(255, 130, 27), opacity=0.65, cast_shadow=False)
            self.meshes.append((body, handles))
        self.center = np.array([0., 0., 0.85])

        @server.on_client_connect
        def connect(client):
            client.camera.position = self.center + [1.7, -1.9, 0.58]
            client.camera.look_at = self.center
            client.camera.up_direction = (0., 0., 1.)

    def draw(self, frame, follow):
        for name, data in self.data.items():
            if name not in frame.poses:
                continue
            data.qpos[:] = frame.poses[name]
            mujoco.mj_kinematics(self.model, data)
        sim, ref = self.data["Simulation"], self.data["Reference"]
        for body, handles in self.meshes:
            for name, handle in handles.items():
                handle.visible = name in frame.poses
                if handle.visible:
                    data = self.data[name]
                    handle.position, handle.wxyz = data.xpos[body].copy(), data.xquat[body].copy()
        center = np.array([*sim.qpos[:2], 0.85])
        if follow:
            for client in self.server.get_clients().values():
                camera = client.camera
                camera.position = camera.position + center - self.center
                camera.look_at = center
        self.center = center
        if "World Model" not in self.data:
            return errors(sim, ref)
        if "World Model" not in frame.poses:
            return errors(sim, ref) + "\n\n**Invalid WM prediction. Resynchronizing.**"
        wm = self.data["World Model"]
        return (f"**Sim / Ref** · {errors(sim, ref)}\n\n"
                f"**WM / Sim** · {errors(wm, sim)}\n\n"
                f"**WM / Ref** · {errors(wm, ref)}\n\n"
                f"Prediction age **{frame.prediction_age} steps**")


def errors(a, b):
    body_mm = 1000 * np.linalg.norm(a.xpos[1:] - b.xpos[1:], axis=1).mean()
    root_mm = 1000 * np.linalg.norm(a.qpos[:3] - b.qpos[:3])
    joint_rad = np.abs(a.qpos[7:] - b.qpos[7:]).mean()
    return f"Body {body_mm:.1f} mm  \nRoot {root_mm:.1f} mm · Joint MAE {joint_rad:.3f} rad"


def run(server, source, args):
    scene = Scene(server, source.robot, source.prediction is not None)
    gui = server.gui
    gui.configure_theme(control_layout="fixed", show_share_button=False, brand_color=(32, 114, 187))
    mode = "Live" if args.ckpt else "Replay"
    gui.add_markdown(f"### {source.robot.name} · {mode}\n`{Path(args.ckpt or args.traj).name}`")
    names = [f"{i + 1} · {name}" for i, name in enumerate(source.names)]
    initial = source.names.index(args.clip) if args.clip else 0
    clip = gui.add_dropdown("Motion", names, initial_value=names[initial])
    encoder = gui.add_dropdown("Encoder", source.encoders, initial_value=args.encoder) if source.encoders else None
    replica = gui.add_slider("Replica", 1, source.replicas, 1, 1) if source.replicas > 1 else None
    with gui.add_folder("Playback"):
        play = gui.add_checkbox("Play", False)
        reset = gui.add_button("Reset")
        step = gui.add_button("Step")
        speed = gui.add_slider("Speed ×", 0.1, 2.0, 0.1, 1.0)
        slider = gui.add_slider("Frame", 0, 1, 1, 0)
    horizon = None
    if source.prediction:
        horizon = gui.add_number("Rollout steps", source.prediction.horizon, min=1, step=1,
                                 hint="Steps before WM synchronization. Editing restarts the clip.")
    with gui.add_folder("Scene"):
        follow = gui.add_checkbox("Follow camera", True)
        for name, layer in {**scene.layers, "Ground": scene.ground}.items():
            toggle = gui.add_checkbox(name, True)
            toggle.on_update(lambda event, node=layer: setattr(node, "visible", event.target.value))
    metrics = gui.add_markdown("")
    events = SimpleQueue()
    reset.on_click(lambda _: events.put("reset"))
    step.on_click(lambda _: events.put("step"))
    slider.on_update(lambda event: events.put(event.target.value) if event.client is not None else None)
    for control in (clip, encoder, replica, horizon):
        if control is not None:
            control.on_update(lambda _: events.put("reset"))

    index = target = 0
    events.put("reset")
    while True:
        started = time.monotonic()
        try:
            command = events.get_nowait()
        except Empty:
            if (not play.value and index == target) or not server.get_clients():
                time.sleep(0.02)
                continue
            command = "seek" if index < target else "advance"
        if command == "reset":
            if horizon is not None:
                source.prediction.horizon = max(1, int(horizon.value))
            source.reset(names.index(clip.value), encoder.value if encoder else None, replica.value - 1 if replica else 0)
            target = 0
            slider.max = max(1, source.length - 1)
        elif command == "advance":
            target = (index + 1) % source.length
        elif command != "seek":
            play.value = False
            target = min(index + 1 if command == "step" else command, source.length - 1)
        # Advance live seeks incrementally so Reset and clip changes remain responsive.
        index = min(target, source.seek_limit)
        frame = source.frame(index)
        if frame.status:
            play.value = False
            target = index
            slider.max = max(1, index)
        with server.atomic():
            errors = scene.draw(frame, follow.value)
            slider.value = target
            score = "" if frame.score is None else f"  \nNormalized return **{frame.score:.4f}**"
            metrics.content = f"**{index * CONTROL_DT:.2f} s** · {index + 1}/{source.length} {frame.status}\n\n{errors}{score}"
        if index == target:
            time.sleep(max(0, CONTROL_DT / speed.value - (time.monotonic() - started)))


def serve(source, args):
    server = viser.ViserServer(host=args.host, port=args.port, label="SuperMimic")
    try:
        run(server, source, args)
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()
