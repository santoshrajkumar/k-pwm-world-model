#!/usr/bin/env python3
"""Trajectory tracking on a physical TurtleBot3 Burger (ROS 2) with MPPI + the K-PWM trained on the
MuJoCo TurtleBot3 (examples/train_turtlebot_mujoco.py).

    model       <repo>/trained_models/tb3_burger/tb3_burger_EM_trained.pkl
                (y = x, y, cos th, sin th; u = 1, v, omega; dt 0.1 s)
    controller  KPWMBelief + MPPI of kpwm_module/utils/wmr/mppi.py, as in
                examples/run_turtlebot_mppi_mujoco.py
    references  kpwm_module/utils/wmr/references.py: 3-lobe, Five-lobe, Circle (dt 0.02 s,
                2510 samples, one counterclockwise lap of 50.2 s starting at (0, 0, 0))

With the robot bringup and the ROS 2 environment sourced, run this script and pick a trajectory from
the prompt (or pass --traj). The reference starts at (0, 0, 0) in the /odom frame; reset the odometry
first, or pass --align to start the reference at the robot's pose when the run begins.

Loop:
    50 Hz (dt 0.02 s): read /odom, publish /cmd_vel, log one sample per tick.
    MPPI plans every 0.1 s (every 5th tick, the K-PWM step) and the command is held in between, as in
    the training data. The belief at a planning tick k is the EKF over the odometry poses at ticks
    k, k-5, ..., k-35 (8 poses, window recentred at its first position) with the mean command between
    consecutive ones; the rollout predicts 20 steps of 0.1 s against the reference at ticks
    k+5, ..., k+100.
    Commands are clipped to v in [0, --v-max] (default 0.22 m/s) and |omega| <= --w-max
    (default 0.95 rad/s).

Safety: odometry timeout 0.5 s, nonfinite command check, Ctrl-C / SIGTERM stop the loop, and zero
velocity is published 20 times on exit.

Output: <repo>/results/tb3_burger_physical/[sim/]<trajectory>/kpwm_mppi_<MMDDYY_HH_MM>.npy (local start
time; a second run in the same minute gets _2, _3, ...) with step_index, reference_time_s, store_state,
store_v, store_omega, store_vel_cmd (and store_true_state with --sim), ref_state and the run settings;
and ..._tracking_plot.jpg.

--sim runs the same loop against the MuJoCo TurtleBot3 instead of ROS (nothing is published);
--sim-noise feeds it the noisy pose (2 cm, 2 deg) instead of the true pose.

Usage (from the repository root):
    source /opt/ros/humble/setup.bash
    python examples/run_turtlebot_mppi_physical.py
    python examples/run_turtlebot_mppi_physical.py --traj five-lobe
    python examples/run_turtlebot_mppi_physical.py --traj 3-lobe --sim
"""
import argparse
from datetime import datetime
import math
import os
from pathlib import Path
import signal
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kpwm_module.utils.wmr import mppi as M  # noqa: E402
from kpwm_module.utils.wmr.references import REFERENCES  # noqa: E402

TRAJECTORIES = {"3-lobe": "3-lobe", "five-lobe": "Five-lobe", "circle": "Circle"}
TICK = 1.0 / 50.0  # s
V_MIN, V_MAX = 0.0, 0.22  # m/s
W_MAX = 0.95  # rad/s
ODOM_TIMEOUT = 0.5  # s
START_TOL = (0.05, math.radians(10.0))  # m, rad
OUT_DIR = ROOT / "results" / "tb3_burger_physical"


def to_y(pose):
    return np.array([pose[0], pose[1], math.cos(pose[2]), math.sin(pose[2])])


def make_reference(trajectory):
    """(3, 2510) x, y, theta at 0.02 s from kpwm_module/utils/wmr/references.py."""
    ref = REFERENCES[TRAJECTORIES[trajectory]]()
    d = np.diff(ref[:2], axis=1) / TICK
    w = np.diff(np.unwrap(ref[2])) / TICK
    print(f"{trajectory}: {ref.shape[1]} samples ({(ref.shape[1] - 1) * TICK:.1f} s), "
          f"extent {np.ptp(ref[0]):.2f} m x {np.ptp(ref[1]):.2f} m, v {np.hypot(*d).min():.3f}-"
          f"{np.hypot(*d).max():.3f} m/s, omega {w.min():+.3f}..{w.max():+.3f} rad/s")
    return ref


def align_reference(ref, pose):
    """Move the reference (starting at (0, 0, 0)) rigidly so it starts at pose."""
    c, s = math.cos(pose[2]), math.sin(pose[2])
    x, y = ref[0], ref[1]
    return np.vstack([pose[0] + c * x - s * y, pose[1] + s * x + c * y,
                      np.angle(np.exp(1j * (ref[2] + pose[2])))])


class KPWMMPPIController:
    """MPPI + K-PWM, called at every control tick (0.02 s); plans every `ratio` (5) ticks, i.e. every
    K-PWM step (0.1 s), and holds the command in between.

    At a planning tick k the belief uses the poses at ticks k, k-5, ..., k-5(C-1) and, between
    consecutive ones, the mean of the commands sent at those 5 ticks: the construction of the
    training data. MPPI rolls out H model steps from tick k against the reference at ticks k+5, k+10,
    ..., k+5H."""

    def __init__(self, ref_state, context, cfg, v_max, seed):
        self.model = M.KPWMBelief(M.MODEL_FILE, context)
        self.ratio = int(round(self.model.dt / TICK))
        if abs(self.ratio * TICK - self.model.dt) > 1e-9:
            raise ValueError(f"K-PWM step {self.model.dt} s is not a multiple of the tick {TICK} s")
        self.context, self.cfg, self.v_max, self.seed = context, cfg, v_max, seed
        self.ref_offsets = torch.arange(1, cfg["horizon"] + 1, device=M.DEV) * self.ratio
        self.set_reference(ref_state)
        self.reset()

    def set_reference(self, ref_state):
        """ref_state (3, N) x, y, theta at the tick rate, held at its end for the last horizon."""
        Y = np.stack([to_y(p) for p in ref_state.T])
        Y = np.concatenate([Y, np.repeat(Y[-1:], self.ratio * self.cfg["horizon"], 0)])
        self.Yref = torch.tensor(Y, dtype=torch.float32, device=M.DEV)

    def reset(self):
        self.ctrl = M.MPPI(self.model, self.cfg, self.v_max, self.seed)
        self.poses, self.cmds = [], []
        self.u = np.zeros(2)

    def warm_up(self, pose, n=5):
        """Compile / cache the GPU kernels before the run, then reset."""
        for k in range(n * self.ratio):
            self.step(pose, k)
        self.reset()

    def _window(self, k):
        r, C = self.ratio, self.context
        ticks = [k - r * (C - 1 - i) for i in range(C)]
        Y = [self.poses[max(t, 0)] for t in ticks]  # before the start: at rest
        U = []
        for a, b in zip(ticks[:-1], ticks[1:]):
            c = [self.cmds[t] if t >= 0 else np.zeros(2) for t in range(a, b)]
            U.append(np.concatenate([[1.0], np.mean(c, 0)]))
        return Y, U

    def step(self, pose, k):
        """pose: odometry at tick k -> (v, omega) for this tick. Plans when k is a multiple of
        `ratio`, else returns the held command."""
        self.poses.append(to_y(pose))
        if k % self.ratio == 0:
            Y, U = self._window(k)
            u = self.ctrl.plan(self.model.belief(Y, U), self.Yref[k + self.ref_offsets])
            if M.DEV.type == "cuda":
                torch.cuda.synchronize()
            self.u = np.clip(np.asarray(u, dtype=float), (V_MIN, -self.cfg["w_max"]),
                             (self.v_max, self.cfg["w_max"]))
        self.cmds.append(self.u.copy())
        return self.u.copy()


def make_ros_node():
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy

    class TurtlebotTracker(Node):
        def __init__(self):
            super().__init__("turtlebot_kpwm_tracker")
            self.pose = np.zeros(3)
            self.twist = np.zeros(2)
            self.last_odom = None
            self.publisher = self.create_publisher(Twist, "/cmd_vel", 1)
            qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
            self.subscription = self.create_subscription(Odometry, "/odom", self._odom_cb, qos)

        def _odom_cb(self, msg):
            position = msg.pose.pose.position
            q = msg.pose.pose.orientation
            yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y ** 2 + q.z ** 2))
            self.pose[:] = position.x, position.y, yaw
            self.twist[:] = msg.twist.twist.linear.x, msg.twist.twist.angular.z
            self.last_odom = time.monotonic()

        def publish_velocity(self, v, omega):
            msg = Twist()
            msg.linear.x = float(v)
            msg.angular.z = float(omega)
            self.publisher.publish(msg)

    return TurtlebotTracker()


class SimRobot:
    """MuJoCo stand-in with the node's interface (pose, twist, publish_velocity)."""

    def __init__(self, noisy, seed):
        from kpwm_module.utils.wmr.plant import TB3Plant
        self.plant = TB3Plant(TICK, seed=seed)
        self.plant.reset(0.0, 0.0, 0.0)
        self.noisy = noisy
        self.cmd = np.zeros(2)
        self.twist = np.zeros(2)
        self._read()

    def _read(self):
        true, noisy = self.plant.observe()
        self.true_pose = true
        self.pose = noisy if self.noisy else true
        self.last_odom = time.monotonic()

    def publish_velocity(self, v, omega):
        self.cmd = np.array([v, omega], dtype=float)

    def tick(self):
        """Advance the plant by one control tick with the last command."""
        self.plant.step(*self.cmd)
        th, d = self.plant.pose()[2], self.plant.d
        self.twist = np.array([math.cos(th) * d.qvel[0] + math.sin(th) * d.qvel[1], d.qvel[5]])
        self._read()


def save_results(trajectory, run_timestamp, ref_state, samples, steps, sim, meta=None):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    trajectory_dir = OUT_DIR / ("sim" if sim else "") / trajectory
    trajectory_dir.mkdir(parents=True, exist_ok=True)
    stem = trajectory_dir / f"kpwm_mppi_{run_timestamp}"
    n = 2
    while stem.with_suffix(".npy").exists():
        stem = trajectory_dir / f"kpwm_mppi_{run_timestamp}_{n}"
        n += 1
    data = {name: values[..., :steps] for name, values in samples.items()}
    data["ref_state"] = ref_state
    data.update(meta or {})
    np.save(stem.with_suffix(".npy"), data)

    state = data["store_true_state"] if "store_true_state" in data else data["store_state"]
    err = np.linalg.norm(state[:2] - ref_state[:2, :steps], axis=0)
    he = np.degrees(np.abs(np.angle(np.exp(1j * (state[2] - ref_state[2, :steps])))))
    fig = Figure()
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    ax.plot(ref_state[0, :steps], ref_state[1, :steps], "r--", label="reference")
    ax.plot(state[0], state[1], "b", label="actual")
    ax.set(xlabel="x [m]", ylabel="y [m]",
           title=f"{trajectory} (MPPI + K-PWM{', sim' if sim else ''}), "
                 f"pos RMSE {np.sqrt(np.mean(err ** 2)):.3f} m")
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend()
    ax.grid(True)
    fig.savefig(stem.with_name(f"{stem.name}_tracking_plot.jpg"))
    print(f"Saved {stem.with_suffix('.npy')}")
    print(f"position RMSE {np.sqrt(np.mean(err ** 2)):.4f} m (max {err.max():.3f}), heading RMSE "
          f"{np.sqrt(np.mean(he ** 2)):.1f} deg")


def run_experiment(trajectory, args, ros_args):
    ref_state = make_reference(trajectory)
    cfg = dict(M.MPPI_CFG, w_max=min(args.w_max, M.MPPI_CFG["w_max"]))
    v_max = min(args.v_max, M.MPPI_CFG["v_max"])
    controller = KPWMMPPIController(ref_state, args.context, cfg, v_max, args.seed)
    n_steps = ref_state.shape[1] - 1
    step_index = np.arange(n_steps)
    samples = {
        "step_index": step_index,
        "reference_time_s": step_index * TICK,
        "store_state": np.zeros((3, n_steps)),
        "store_v": np.zeros(n_steps),
        "store_omega": np.zeros(n_steps),
        "store_vel_cmd": np.zeros((2, n_steps)),
    }
    if args.sim:
        samples["store_true_state"] = np.zeros((3, n_steps))
    steps = 0
    running = True
    run_started = datetime.now().astimezone()
    run_timestamp = run_started.strftime("%m%d%y_%H_%M")
    print(f"K-PWM: {M.MODEL_FILE} (z_dim {controller.model.nz}, dt {controller.model.dt} s); "
          f"device {M.DEV}; MPPI plans every {controller.ratio * TICK:.2f} s, loop {1 / TICK:.0f} Hz; "
          f"v <= {v_max:.2f} m/s, |omega| <= {cfg['w_max']:.2f} rad/s")
    controller.warm_up(np.zeros(3))

    def request_stop(signum, frame):
        nonlocal running
        running = False

    rclpy = None
    if not args.sim:
        import rclpy
        from rclpy.signals import SignalHandlerOptions
        rclpy.init(args=ros_args, signal_handler_options=SignalHandlerOptions.NO)
    ros_ok = (lambda: rclpy.ok()) if rclpy else (lambda: True)  # noqa: E731
    old_sigint = signal.signal(signal.SIGINT, request_stop)
    old_sigterm = signal.signal(signal.SIGTERM, request_stop)
    node = None
    try:
        node = SimRobot(args.sim_noise, args.seed) if args.sim else make_ros_node()
        log = print if args.sim else node.get_logger().info
        warn = print if args.sim else node.get_logger().warning
        log(f"Waiting for /odom (kpwm_mppi, {trajectory})")
        while running and ros_ok() and node.last_odom is None:
            rclpy.spin_once(node, timeout_sec=0.1)
        if not running or not ros_ok():
            return

        start = node.pose.copy()
        if args.align:
            ref_state = align_reference(ref_state, start)
            controller.set_reference(ref_state)
            log(f"Reference aligned to the start pose ({start[0]:.3f}, {start[1]:.3f}, "
                f"{math.degrees(start[2]):.1f} deg)")
        else:
            dp = math.hypot(*(start[:2] - ref_state[:2, 0]))
            dh = abs(math.remainder(start[2] - ref_state[2, 0], 2 * math.pi))
            if dp > START_TOL[0] or dh > START_TOL[1]:
                warn(f"Robot starts {dp:.3f} m / {math.degrees(dh):.1f} deg from the reference start "
                     "(0, 0, 0): reset the odometry or use --align")

        while running and ros_ok() and steps < n_steps:
            loop_start = time.monotonic()
            if not args.sim:
                rclpy.spin_once(node, timeout_sec=0.0)
            if time.monotonic() - node.last_odom > ODOM_TIMEOUT:
                raise RuntimeError("Odometry timed out")

            vel_cmd = controller.step(node.pose.copy(), steps)
            if not np.all(np.isfinite(vel_cmd)):
                raise RuntimeError("Controller returned a nonfinite velocity command")
            if not running or not ros_ok():
                break
            if time.monotonic() - node.last_odom > ODOM_TIMEOUT:
                raise RuntimeError("Odometry timed out during the solve")
            vel_cmd = np.clip(vel_cmd, (V_MIN, -W_MAX), (V_MAX, W_MAX))
            node.publish_velocity(*vel_cmd)
            samples["store_state"][:, steps] = node.pose
            if args.sim:
                samples["store_true_state"][:, steps] = node.true_pose
            samples["store_v"][steps], samples["store_omega"][steps] = node.twist
            samples["store_vel_cmd"][:, steps] = vel_cmd

            steps += 1
            if args.sim:
                node.tick()
                continue
            remaining = TICK - (time.monotonic() - loop_start)
            if remaining > 0.0:
                time.sleep(remaining)
    finally:
        try:
            if node is not None and not args.sim and rclpy.ok():
                node.get_logger().info("Stopping robot")
                for _ in range(20):
                    node.publish_velocity(0.0, 0.0)
                    time.sleep(0.01)
        finally:
            if node is not None and not args.sim:
                node.destroy_node()
            if rclpy is not None:
                rclpy.try_shutdown()
            signal.signal(signal.SIGINT, old_sigint)
            signal.signal(signal.SIGTERM, old_sigterm)
            if steps:
                save_results(trajectory, run_timestamp, ref_state, samples, steps, args.sim,
                             meta={"run_started": run_started.isoformat(timespec="seconds"),
                                   "run_timestamp": run_timestamp, "plan_period_s": controller.ratio * TICK, "v_max": v_max,
                                   "w_max": cfg["w_max"], "context": args.context, "mppi": cfg,
                                   "seed": args.seed, "align": bool(args.align),
                                   "model_file": str(M.MODEL_FILE), "sim": bool(args.sim),
                                   "sim_noise": bool(args.sim_noise)})


def user_prompt(title, options):
    print(title)
    numbered = {}
    for number, (value, label) in enumerate(options.items(), start=1):
        numbered[str(number)] = value
        print(f"  {number}. {label}")
    while True:
        choice = input(f"Enter 1-{len(numbered)}: ").strip()
        if choice in numbered:
            return numbered[choice]
        print(f"Please enter a number from 1 to {len(numbered)}.")


def main(args=None):
    argv = sys.argv if args is None else [sys.argv[0], *args]
    parser = argparse.ArgumentParser(
        description="TurtleBot3 Burger trajectory tracking (ROS 2 or --sim) with MPPI + the MuJoCo-trained K-PWM.")
    parser.add_argument("--traj", choices=list(TRAJECTORIES),
                        help="3-lobe, five-lobe or circle; prompt if omitted.")
    parser.add_argument("--sim", action="store_true",
                        help="Run against the MuJoCo TurtleBot3 instead of ROS (no robot).")
    parser.add_argument("--sim-noise", action="store_true",
                        help="With --sim, feed the controller the noisy pose (2 cm, 2 deg).")
    parser.add_argument("--align", action="store_true",
                        help="Start the reference at the robot's pose instead of (0, 0, 0) in /odom.")
    parser.add_argument("--v-max", type=float, default=V_MAX, help="Speed bound for MPPI [m/s].")
    parser.add_argument("--w-max", type=float, default=W_MAX, help="Turn-rate bound for MPPI [rad/s].")
    parser.add_argument("--context", type=int, default=M.CONTEXT,
                        help="Odometry poses in the K-PWM belief window.")
    parser.add_argument("--seed", type=int, default=0, help="Seed of MPPI's sampling (and --sim-noise).")
    try:
        from rclpy.utilities import remove_ros_args
        cli = remove_ros_args(args=argv)[1:]
    except ImportError:
        cli = argv[1:]
    a = parser.parse_args(cli)
    if not os.path.exists(M.MODEL_FILE):
        sys.exit(f"Trained model not found: {M.MODEL_FILE}\n"
                 f"Train it first: python examples/train_turtlebot_mujoco.py")
    try:
        trajectory = a.traj or user_prompt("Select a trajectory", TRAJECTORIES)
    except (EOFError, KeyboardInterrupt):
        print("\nExperiment cancelled.")
        return
    run_experiment(trajectory, a, argv)


if __name__ == "__main__":
    main()
