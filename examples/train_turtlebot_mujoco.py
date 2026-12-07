"""Train K-PWM on the MuJoCo TurtleBot3 Burger.

1. If <repo>/data/tb3_burger_training_data.npy does not exist, collect it (30 runs of 50 s of
   sinusoidal (v, omega) commands, true and noisy pose; kpwm_module/utils/wmr/collect_training_data.py).
2. Train K-PWM with GECM on 15 of the runs using the noisy pose (kpwm_module/utils/wmr/train_kpwm.py);
   the model is saved to <repo>/trained_models/tb3_burger/tb3_burger_EM_trained.pkl.

Then track references with MPPI: python -m kpwm_module.utils.wmr.mppi

Usage (from the repository root): python examples/train_turtlebot_mujoco.py
"""
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from kpwm_module.utils.wmr import collect_training_data, train_kpwm  # noqa: E402


def main():
    if not os.path.exists(train_kpwm.DATA_FILE):
        collect_training_data.main()
    train_kpwm.main()


if __name__ == "__main__":
    main()
