"""Collect K-PWM training data from the MuJoCo TurtleBot3 Burger with sinusoidal (v, omega) commands.

30 runs of 50 s at dt 0.1 s; command k is held over [t_k, t_k + dt). Per run, all parameters drawn
uniformly (seed 0):
    v(t)     = c_v + a_v sin(2 pi f_v t + phi_v),  a_v ~ U(0, V/2), c_v ~ U(a_v, V - a_v), V = 0.2201 m/s
    omega(t) = clip(c_w + a_w sin(2 pi f_w t + phi_w), -w_cap(t), w_cap(t)),
               a_w ~ U(0, 2.84), c_w ~ U(-(2.84 - a_w), 2.84 - a_w),
               w_cap(t) = min(2.84, 2 (V - v(t)) / L)   (no wheel saturation)
    f ~ U(0.02, 0.5) Hz, phi ~ U(0, 2 pi), initial heading ~ U(-pi, pi).
Saved to <repo>/data/tb3_burger_training_data.npy: {"Sine": {run: {"dt", "time", "true_output",
"noisy_output" (3, T) = x, y, theta, "vel_cmd" (2, T) = v, omega, "noise_std", "params"}}}.

Usage (from the repository root): python -m kpwm_module.utils.wmr.collect_training_data
"""
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, ROOT)

from kpwm_module.utils.wmr.plant import TB3Plant  # noqa: E402

N_RUNS, SECONDS, DT = 30, 50.0, 0.1
W_MAX = 2.84
F_MIN, F_MAX = 0.02, 0.5
SEED = 0
OUT = os.path.join(ROOT, "data", "tb3_burger_training_data.npy")


def main():
    rng = np.random.default_rng(SEED)
    plant = TB3Plant(DT, seed=SEED)
    v_max = plant.v_max
    T = int(round(SECONDS / DT)) + 1
    t = np.arange(T) * DT
    runs = {}
    for i in range(1, N_RUNS + 1):
        a_v = rng.uniform(0, v_max / 2)
        a_w = rng.uniform(0, W_MAX)
        prm = dict(a_v=a_v, c_v=rng.uniform(a_v, v_max - a_v), f_v=rng.uniform(F_MIN, F_MAX),
                   phi_v=rng.uniform(0, 2 * np.pi),
                   a_w=a_w, c_w=rng.uniform(-(W_MAX - a_w), W_MAX - a_w),
                   f_w=rng.uniform(F_MIN, F_MAX), phi_w=rng.uniform(0, 2 * np.pi),
                   theta0=rng.uniform(-np.pi, np.pi))
        v = np.clip(prm["c_v"] + prm["a_v"] * np.sin(2 * np.pi * prm["f_v"] * t + prm["phi_v"]), 0, v_max)
        w_sine = prm["c_w"] + prm["a_w"] * np.sin(2 * np.pi * prm["f_w"] * t + prm["phi_w"])
        w_cap = np.minimum(W_MAX, 2 * (v_max - v) / plant.L)
        w = np.clip(w_sine, -w_cap, w_cap)

        plant.reset(0.0, 0.0, prm["theta0"])
        true, noisy = np.zeros((3, T)), np.zeros((3, T))
        for k in range(T):
            true[:, k], noisy[:, k] = plant.observe()
            plant.step(v[k], w[k])
        runs[i] = {"dt": DT, "time": t, "true_output": true, "noisy_output": noisy,
                   "vel_cmd": np.stack([v, w]),
                   "noise_std": {"pos_m": plant.pos_std, "heading_rad": plant.heading_std},
                   "params": prm}
        print(f"run {i:>2}: travelled {np.hypot(*np.diff(true[:2], axis=1)).sum():.2f} m")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    np.save(OUT, {"Sine": runs}, allow_pickle=True)
    print(f"saved {N_RUNS} runs to {OUT}")


if __name__ == "__main__":
    main()
