"""Replay a logged MPPI run in MuJoCo and save an animation, with the reference drawn in red on
the floor.

The run's logged MuJoCo state (qpos at every control step) is set and rendered offscreen, so the
replay is exactly the logged run. MP4 is written if imageio-ffmpeg is installed, otherwise GIF.

Usage (from the repository root):
    python -m kpwm_module.utils.wmr.replay results/tb3_burger_mppi/runs/3-lobe_seed0.npz
"""
import argparse
import os

import mujoco
import numpy as np

from kpwm_module.utils.wmr.plant import MODEL_XML

REF_RGBA = np.array([0.9, 0.05, 0.05, 1.0], dtype=np.float32)
REF_WIDTH = 0.006  # capsule radius (m)
REF_Z = 0.004      # height above the floor (m)


def _add_reference(scene, ref_xy):
    """Append the reference polyline to the scene as thin red capsules lying on the floor."""
    for p, q in zip(ref_xy[:-1], ref_xy[1:]):
        if scene.ngeom >= scene.maxgeom:
            break
        g = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3),
                            np.eye(3).ravel(), REF_RGBA)
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, REF_WIDTH,
                             np.array([p[0], p[1], REF_Z]), np.array([q[0], q[1], REF_Z]))
        scene.ngeom += 1


def _camera(ref_xy, fovy_deg, aspect, elevation=-60.0, azimuth=90.0, margin=1.25):
    """Free camera looking at the reference's bounding box and far enough away to fit all of it."""
    lo, hi = ref_xy.min(0), ref_xy.max(0)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, 0.0]
    half = margin * max((hi[0] - lo[0]) / (2 * aspect), (hi[1] - lo[1]) / 2, 0.3)
    cam.distance = half / np.tan(np.radians(fovy_deg) / 2) / np.sin(np.radians(-elevation)) ** 0.5
    cam.elevation, cam.azimuth = elevation, azimuth
    return cam


def _write(frames, path, fps):
    if path.endswith(".mp4"):
        try:
            import imageio.v2 as imageio
            imageio.mimsave(path, frames, fps=fps, codec="libx264", quality=8, macro_block_size=1)
            return path
        except Exception as e:  # imageio / imageio-ffmpeg missing: fall back to GIF
            print(f"MP4 writer unavailable ({type(e).__name__}: {e}); writing GIF instead")
            path = path[:-4] + ".gif"
    from PIL import Image
    imgs = [Image.fromarray(f) for f in frames]
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=int(round(1000 / fps)), loop=0,
                 optimize=True)
    return path


def render_run(run, out_path, speed=2.5, width=640, height=480, title=None):
    """run: dict (or npz) with 'qpos' (T, nq), 't' (T,), 'ref' (T, 3). Returns the written path."""
    m = mujoco.MjModel.from_xml_path(MODEL_XML)
    m.vis.global_.offwidth = max(int(m.vis.global_.offwidth), width)
    m.vis.global_.offheight = max(int(m.vis.global_.offheight), height)
    d = mujoco.MjData(m)
    qpos, t, ref_xy = np.asarray(run["qpos"]), np.asarray(run["t"]), np.asarray(run["ref"])[:, :2]
    dt = float(t[1] - t[0])
    fps = min(30.0, speed / dt)
    every = max(1, int(round(speed / (dt * fps))))
    cam = _camera(ref_xy, float(m.vis.global_.fovy), width / height)
    frames = []
    with mujoco.Renderer(m, height, width, max_geom=len(ref_xy) + 2000) as r:
        for k in range(0, len(qpos), every):
            d.qpos[:] = qpos[k]
            mujoco.mj_forward(m, d)
            r.update_scene(d, camera=cam)
            _add_reference(r.scene, ref_xy)
            frames.append(r.render().copy())
    if title:
        print(f"{title}: {len(frames)} frames at {fps:.0f} fps ({speed:g}x real time)")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    return _write(frames, out_path, fps)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", help="Logged run (.npz from mppi.py, with qpos).")
    p.add_argument("--out", help="Output .mp4 or .gif (default: next to the run).")
    p.add_argument("--speed", type=float, default=2.5, help="Playback speed relative to real time.")
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    a = p.parse_args()
    out = a.out or os.path.splitext(a.run)[0] + ".mp4"
    print("saved", render_run(np.load(a.run), out, a.speed, a.width, a.height, os.path.basename(a.run)))


if __name__ == "__main__":
    main()
