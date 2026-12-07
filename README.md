K-PWM
=====

**Control-Oriented Structured Bilinear World Models under Partial Observation**

A probabilistic world model with Koopman-bilinear latent dynamics, a neural observation decoder and
EKF/RTS inference, trained by generalized expectation conditional maximization (GECM) and used inside
uncertainty-aware MPPI.

[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![MuJoCo](https://img.shields.io/badge/MuJoCo-3.x-0F4C81)](https://mujoco.org/)
[![arXiv](https://img.shields.io/badge/arXiv-2611.11521-b31b1b.svg)](https://arxiv.org/abs/2611.11521)
[![NeurIPS 2026](https://img.shields.io/badge/NeurIPS-2026-8A2BE2.svg)](https://neurips.cc/virtual/2026/loc/atlanta/poster/152141)

<table>
  <tr>
    <td align="center" width="33%"><img src="results/tb3_burger_physical/physical_exp_videos/3-lobe-trajectory.gif" alt="Physical TurtleBot3, 3-lobe" width="100%"><br><b>3-lobe</b></td>
    <td align="center" width="33%"><img src="results/tb3_burger_physical/physical_exp_videos/five-lobe-trajectory.gif" alt="Physical TurtleBot3, Five-lobe" width="100%"><br><b>Five-lobe</b></td>
    <td align="center" width="33%"><img src="results/tb3_burger_physical/physical_exp_videos/circle-trajectory.gif" alt="Physical TurtleBot3, Circle" width="100%"><br><b>Circle</b></td>
  </tr>
</table>

*Zero-shot sim-to-real: a physical TurtleBot3 Burger running MPPI + the K-PWM trained only in MuJoCo.
Videos are sped up. The red curve is the robot's trajectory, drawn on the video by visual estimation as a viewing aid; it can be slightly
inaccurate and is not the reference or a measurement. Tracking errors (from the logged odometry) are in
[TurtleBot3 example](#turtlebot3-example).*


<table>
  <tr>
    <td align="center" width="33%"><a href="results/tb3_burger_mppi/3-lobe_best_seed3.mp4"><img src="results/tb3_burger_mppi/3-lobe_best_seed3.gif" alt="3-lobe" width="100%"></a><br><b>3-lobe</b></td>
    <td align="center" width="33%"><a href="results/tb3_burger_mppi/five-lobe_best_seed0.mp4"><img src="results/tb3_burger_mppi/five-lobe_best_seed0.gif" alt="Five-lobe" width="100%"></a><br><b>Five-lobe</b></td>
    <td align="center" width="33%"><a href="results/tb3_burger_mppi/circle_best_seed1.mp4"><img src="results/tb3_burger_mppi/circle_best_seed1.gif" alt="Circle" width="100%"></a><br><b>Circle</b></td>
  </tr>
</table>

*MPPI + K-PWM on the MuJoCo TurtleBot3 Burger from noisy pose measurements, tracking the 3-lobe,
Five-lobe and Circle references (red, on the floor); best of 5 seeds each.
Videos are sped up. Click a replay for the full-resolution MP4.*


What this is
------------

World models for control need latent dynamics that are expressive enough for nonlinear systems and
structured enough for planning. K-PWM learns, from noisy and partial vector-valued measurements:

- **Koopman-bilinear latent dynamics**: the latent state evolves linearly, with a transition that
  depends affinely on the action through learned generator matrices, plus Gaussian process noise.
- **A nonlinear observation decoder**: an MLP maps the latent state to the measurements, plus Gaussian
  measurement noise.
- **Model-induced inference**: the extended Kalman filter and Rauch–Tung–Striebel smoother of the learned
  model itself, with no separately trained inference network.

Because the transition is bilinear in state and action, the Gaussian belief propagates exactly through
the latent transition, and MPPI rollouts are a batched matrix product per step. This repository contains
the K-PWM library (initialization, GECM training, filtering/smoothing, prediction) and an end-to-end
TurtleBot3 example: data collection and training in MuJoCo, MPPI tracking in MuJoCo, and the same
controller on a physical TurtleBot3 over ROS 2.

> **Note:** The datasets of the original manuscript are currently being prepared for open-source
> release. In the meantime, for a quick check, we ship K-PWM for the TurtleBot3 Burger wheeled robot,
> including physical deployment.


TurtleBot3 example
------------------

The TurtleBot3 runs are not reported in the paper; they ship as a complete, small example of the
pipeline. The model observes only the noisy robot pose (position and heading) every 0.1 s, with 2 cm and
2° measurement noise; the latent dimension selected by the initialization is 18. MPPI (512 samples, 2 s
horizon) tracks 50.2 s references.

**Training data.** The model is trained on 15 of 30 simulated 50 s runs with sinusoidal linear and
angular velocity commands, picked at random; the other 15 are not used. Each run is cut into 10 s
windows every 5 s, each recentred to start at the origin, giving 135 training trajectories. The
Koopman-consistent initialization uses 10 of them; GECM uses all 135. The decoder is fitted on 80% of
the windows, with the rest only monitored. There is no separate validation set for the world model: the
tracking references (3-lobe, Five-lobe, Circle) differ from the sinusoidal training commands.

**Zero-shot sim-to-real.** The K-PWM trained only on MuJoCo data is deployed on a physical TurtleBot3
Burger without fine-tuning or any real-robot data (zero-shot sim-to-real transfer of the world model),
inside the same MPPI controller and settings as in simulation, with |ω| capped at 0.95 rad/s for safety.
The controller runs in closed loop: the EKF belief is updated from wheel odometry (`/odom`) at every
planning step.

The videos of the physical runs are at the top of this page.

| Reference | MuJoCo, 5 seeds: position / heading RMSE | MuJoCo, 5 seeds: computation per step | Physical TurtleBot3, 5 runs: position / heading RMSE |
|---|---|---|---|
| 3-lobe    | 2.42 ± 0.17 cm / 5.7 ± 0.5°  | 12.4 ± 0.3 ms | 4.40 ± 0.08 cm / 9.2 ± 0.7°  |
| Five-lobe | 2.63 ± 0.25 cm / 10.1 ± 0.6° | 12.5 ± 0.3 ms | 5.62 ± 0.41 cm / 17.4 ± 0.2° |
| Circle    | 2.46 ± 0.18 cm / 5.5 ± 0.2°  | 12.4 ± 0.3 ms | 4.36 ± 0.39 cm / 6.7 ± 0.4°  |

Computation per step is the EKF belief plus the MPPI plan, averaged over each run (first 5 steps,
GPU warm-up, excluded) and then over the 5 seeds, on an NVIDIA RTX 3080 Laptop GPU; the control
period is 100 ms. MuJoCo errors are measured on the true pose. Physical errors are measured against wheel odometry
(`/odom`), which is itself an estimate (no motion capture), so they are not the robot's true tracking
error and are not strictly comparable with the MuJoCo numbers. The MuJoCo plant is the ROBOTIS
TurtleBot3 Burger model; MuJoCo observations are poses with white noise, while the robot reports smooth,
drifting odometry.


Installation
------------

```bash
git clone https://github.com/santoshrajkumar/k-pwm-world-model-control.git
cd k-pwm-world-model-control
pip install -r requirements.txt
```

Requires Python 3.10+, PyTorch 2.x (a CUDA build is recommended for MPPI), MuJoCo 3.x and NumPy 2.
`imageio` + `imageio-ffmpeg` (included) write replays as MP4; without them replays are saved as GIF.

The physical TurtleBot3 runs additionally need ROS 2 (tested with Humble) and the TurtleBot3 bringup;
see [requirements-physical.txt](requirements-physical.txt). Nothing else in the repository needs ROS.


Quick start
-----------

Train K-PWM on your own trajectories: `Y` of shape `(n_traj, n_t, n_y)` and `U` of shape
`(n_traj, n_t - 1, n_u)` with a leading constant column of ones (the bias input).

```python
import numpy as np, torch
from kpwm_module import KPWM, KPWM_latent_init, to_torch_auto, train_kpwm_model

# Koopman-consistent initialization: delay-Hankel SVD -> latent dimension, Legendre lift, ridge generators
init = KPWM_latent_init(Y_data=Y, U_data=U, q=10, dt=dt)          # needs more than 10 trajectories
V = to_torch_auto(np.stack(init.init_gen(n_selected=10, energy_threshold=0.99, degree=3, ridge=1e-6)))
Sig_w, mu_0, Sig_0 = map(to_torch_auto, (init.Sigma_w, init.mu_0, init.Sigma_0))
Yt, Ut = to_torch_auto(Y), to_torch_auto(U)
N, n_y, dev = Sig_w.shape[0], Yt.shape[2], Yt.device

WM = KPWM(Yt, Ut * dt, V, torch.zeros(n_y, N, device=dev), torch.zeros(n_y, device=dev),
          Sig_w=Sig_w, Sig_v=1e-2 * torch.eye(n_y, device=dev), mu_0=mu_0, Sig_0=Sig_0,
          decoder_input_dim=N, decoder_hidden_dims=[2 * N], decoder_output_dim=n_y,
          n_epochs=1000, lr_rate=1e-2, compute_log_likelihood=True)
WM.set_regularization(fixed_G=1e-3, fixed_w=1e-5, fixed_v=1e-5, fixed_0=1e-5)   # ridge + eigenvalue floors

# GECM (Algorithm 1): keeps the best iterate, stops after 10 iterations without gain (20 <= iter <= 200)
WM, out = train_kpwm_model(WM, name="my_system", save_dir="trained_models/my_system")

# Filtered observation estimates on new data: the estimate of y_t uses y_0 .. y_t
y_hat, y_cov = WM.predict_yf(Y_test, U_test, dt=dt, return_cov=True)
```

`predict_yf` is the causal (filtering) estimate, not a forecast. For smoothed estimates, run
`kpwm_module.kalman_rauch.Kalman_Rauch_Step` (EKF + RTS) and decode the latent means with
`WM.get_y_estimates`.

### Examples

From the repository root:

| Script | What it does |
|---|---|
| [`examples/train_turtlebot_mujoco.py`](examples/train_turtlebot_mujoco.py) | Collects the MuJoCo TurtleBot3 data (if missing) and trains K-PWM with GECM |
| [`examples/run_turtlebot_mppi_mujoco.py`](examples/run_turtlebot_mppi_mujoco.py) | MPPI + K-PWM on 3-lobe, Five-lobe and Circle for seeds 0–4; logs metrics, plots and MuJoCo replays of the best seed |
| [`examples/run_turtlebot_mppi_physical.py`](examples/run_turtlebot_mppi_physical.py) | The same controller on a physical TurtleBot3 over ROS 2 at 50 Hz (`--sim` runs the identical loop in MuJoCo) |

```bash
python examples/train_turtlebot_mujoco.py
python examples/run_turtlebot_mppi_mujoco.py                       # --seeds 0 1 --shapes 3-lobe --no-video
python examples/run_turtlebot_mppi_physical.py --traj 3-lobe --sim  # dry run without the robot
python -m kpwm_module.utils.wmr.replay results/tb3_burger_mppi/runs/circle_seed1.npz
```

A trained model is included in `trained_models/tb3_burger/`, so the MPPI examples run without retraining.


How it works
------------

**Initialization.** Delay coordinates of the measurements (τ = 10) are stacked into a Hankel matrix;
its SVD rank is chosen by an energy threshold, and the reduced coordinates are lifted with Legendre
polynomials (degree 3). This fixes the latent dimension. The generators are fitted by ridge regression of
the explicit-Euler model, and `Σ_w`, `μ_0`, `Σ_0` are taken from the residuals and initial lifted states.

**E-step.** EKF forward pass and RTS backward pass over every training trajectory, linearizing the
decoder at the predicted mean; this gives smoothed means, covariances and lag-one cross-covariances.

**CM-steps.** Closed-form updates of the generators (ridge-regularized least squares on the smoothed
second moments), `Σ_w`, `Σ_v`, `μ_0` and `Σ_0`, with eigenvalue floors on the covariances, plus a
gradient-based update of the decoder (full-batch Adam on the smoothed means).

**Model selection.** Each iteration is scored by the regularized log-likelihood per observed scalar;
the best iterate is kept and training stops after 10 iterations without an improvement of more than
1e-3.

**MPPI.** At each control step the belief `N(μ, Σ)` comes from the model's EKF. MPPI samples action
sequences around the shifted nominal plan with temporally correlated noise, draws one latent sample per
candidate from the belief, rolls the bilinear dynamics forward, decodes, and scores tracking, smoothness,
effort and the trace of the propagated latent covariance; the plan is the softmax-weighted average of the
candidates. For the TurtleBot3 the belief is the EKF over the last 8 measurements, recentred at the first
of them (as the training windows are).


Repository layout
-----------------

```
kpwm_module/
├── kpwm_init.py            Koopman-consistent initialization (Hankel SVD, Legendre lift, generators)
├── kpwm_learn.py           KPWM model: GECM CM-steps, log-likelihood / ELBO, predict_yf
├── kalman_rauch.py         batched EKF + RTS smoother
├── nn_decoder.py           MLP decoder and its training
└── utils/
    ├── training.py         GECM loop with incumbent selection and early stopping
    └── wmr/                TurtleBot3 Burger (MuJoCo plant, references, data, training, MPPI, replay)
        └── mujoco_model/   TurtleBot3 Burger MJCF (Apache-2.0)

examples/                   training, MuJoCo MPPI and physical MPPI entry points
data/                       MuJoCo TurtleBot3 training data
trained_models/             trained TurtleBot3 K-PWM
results/                    MuJoCo MPPI runs and physical TurtleBot3 runs
requirements.txt            core dependencies
requirements-physical.txt   optional ROS 2 dependencies for the physical robot
```


Citation
--------

If you use K-PWM, please cite the paper:

> S. M. Rajkumar, S. Narayanan, S. E. Otto and D. Goswami, "K-PWM: Control-Oriented Structured
> Bilinear World Models under Partial Observation," [NeurIPS 2026](https://neurips.cc/virtual/2026/loc/atlanta/poster/152141). [arXiv:2611.11521](https://arxiv.org/abs/2611.11521).

```bibtex
@inproceedings{rajkumar2026kpwm,
  title     = {K-{PWM}: Control-Oriented Structured Bilinear World Models under Partial Observation},
  author    = {Santosh Mohan Rajkumar and Sriram Narayanan and Samuel E. Otto and Debdipta Goswami},
  booktitle = {The Fortieth Annual Conference on Neural Information Processing Systems},
  year      = {2026}
}
```


License
-------

The TurtleBot3 Burger MuJoCo model in `kpwm_module/utils/wmr/mujoco_model/` is distributed under its own
Apache-2.0 license ([LICENSE](kpwm_module/utils/wmr/mujoco_model/LICENSE)).
