"""Track references with MPPI + the trained K-PWM on the MuJoCo TurtleBot3 Burger.

Loads <repo>/trained_models/tb3_burger/tb3_burger_EM_trained.pkl (train it first with
python examples/train_turtlebot_mujoco.py) and runs kpwm_module/utils/wmr/mppi.py: the 3-lobe,
Five-lobe and Circle references for seeds 0..4, logged to <repo>/results/tb3_burger_mppi/, then a
MuJoCo replay of the best seed of each reference with the reference in red on the floor.

Usage (from the repository root):
    python examples/run_turtlebot_mppi_mujoco.py
    python examples/run_turtlebot_mppi_mujoco.py --seeds 0 1 --shapes 3-lobe Circle --no-video
Every option of kpwm_module.utils.wmr.mppi is accepted (--help lists them).
"""
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from kpwm_module.utils.wmr import mppi  # noqa: E402


def main():
    if not os.path.exists(mppi.MODEL_FILE):
        sys.exit(f"Trained model not found: {mppi.MODEL_FILE}\n"
                 f"Train it first: python examples/train_turtlebot_mujoco.py")
    mppi.main()


if __name__ == "__main__":
    main()
