"""MuJoCo TurtleBot3 Burger driven by (v, omega) commands, returning the true and the noisy pose."""
import os

import mujoco
import numpy as np

MODEL_XML = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mujoco_model",
                         "scene_turtlebot3_burger.xml")


class TB3Plant:
    """(v, omega) -> wheel speeds (radius R, track L, limited to the actuator ctrlrange). The pose
    noise stds come from the model's base_pos / base_quat sensor noise (0.02 m, 2 deg); MuJoCo does
    not apply sensor noise, so it is added here, one draw per control step."""

    R, L = 0.033, 0.16

    def __init__(self, dt, seed=0):
        self.m = mujoco.MjModel.from_xml_path(MODEL_XML)
        self.d = mujoco.MjData(self.m)
        sp, sq = self.m.sensor("base_pos"), self.m.sensor("base_quat")
        self.sp = slice(int(sp.adr[0]), int(sp.adr[0]) + 3)
        self.sq = slice(int(sq.adr[0]), int(sq.adr[0]) + 4)
        self.pos_std = float(self.m.sensor_noise[sp.id])
        self.heading_std = float(self.m.sensor_noise[sq.id])
        self.rng = np.random.default_rng(seed)
        self._noisy = None
        self.n_sub = int(round(dt / self.m.opt.timestep))
        self.wmax = float(self.m.actuator_ctrlrange[0, 1])
        self.v_max = self.wmax * self.R
        self.al = self.m.actuator("wheel_left").id
        self.ar = self.m.actuator("wheel_right").id

    def reset(self, x, y, th):
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[:3] = [x, y, 0.0]
        self.d.qpos[3:7] = [np.cos(th / 2), 0, 0, np.sin(th / 2)]
        mujoco.mj_forward(self.m, self.d)
        for _ in range(100):
            mujoco.mj_step(self.m, self.d)
        self._noisy = None

    def step(self, v, w):
        self.d.ctrl[self.al] = np.clip((v - w * self.L / 2) / self.R, -self.wmax, self.wmax)
        self.d.ctrl[self.ar] = np.clip((v + w * self.L / 2) / self.R, -self.wmax, self.wmax)
        for _ in range(self.n_sub):
            mujoco.mj_step(self.m, self.d)
        self._noisy = None

    def pose(self):
        mujoco.mj_fwdPosition(self.m, self.d)
        mujoco.mj_sensorPos(self.m, self.d)
        x, y = self.d.sensordata[self.sp][:2]
        w, qx, qy, qz = self.d.sensordata[self.sq]
        return np.array([x, y, np.arctan2(2 * (w * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))])

    def noisy_pose(self):
        if self._noisy is None:
            p = self.pose()
            n = self.rng.standard_normal(3) * np.array([self.pos_std, self.pos_std, self.heading_std])
            self._noisy = np.array([p[0] + n[0], p[1] + n[1], np.angle(np.exp(1j * (p[2] + n[2])))])
        return self._noisy.copy()

    def observe(self):
        """(true pose, noisy pose), each (x, y, theta)."""
        return self.pose(), self.noisy_pose()
