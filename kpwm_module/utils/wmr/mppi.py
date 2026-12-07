"""MPPI with K-PWM (Algorithm 2) tracking references with the MuJoCo TurtleBot3 Burger.

Every 0.1 s the controller sees only the noisy pose:
    belief     EKF (decoder h_zeta = WM.MLP, the model's Sig_w, Sig_v) over the last CONTEXT
               measurements, recentred at the first of them -> N(mu, Sigma)
    candidates S sequences over L steps around the shifted previous plan, temporally correlated
               Gaussian noise, clipped to v in [0, v_max], |omega| <= w_max
    rollouts   z^(s) ~ N(mu, Sigma) per candidate, noise-free bilinear dynamics, decoded by h_zeta
    cost       sum_l gamma^l [q_p |p - p_ref|^2 + q_h |(cos, sin) - ref|^2 + q_du |Delta a / range|^2
                              + lambda_a |a|^2 + lambda_unc tr(Sigma^roll_l)]
    update     w = softmax(-((J - min J) / std J) / temperature); apply the first action, shift.
Tracking errors are computed on the true pose. Every reference (3-lobe, Five-lobe,
Circle) is run for every seed (default 0..4; the seed sets the measurement noise and MPPI's
sampling). Reads <repo>/trained_models/tb3_burger/tb3_burger_EM_trained.pkl (train_kpwm.py) and
writes to <repo>/results/tb3_burger_mppi/:
    runs/<shape>_seed<s>.npz   logged run: t, pose (true), meas (noisy), cmd, ref, step_s, qpos
    metrics.json, metrics.csv  per-run metrics, per-shape mean / std over seeds, best seed
    mppi.log                   console log
    tracking_xy_best.png       x-y tracking of the best seed of each shape
    tracking_xy_all_seeds.png  x-y tracking of every seed
    <shape>_best_seed<s>.mp4   MuJoCo replay of the best seed (lowest position RMSE), reference
                               in red on the floor (GIF if imageio-ffmpeg is not installed)

Usage (from the repository root):
    python -m kpwm_module.utils.wmr.mppi [--seeds 0 1 2 3 4] [--shapes 3-lobe Five-lobe Circle]
                                         [--no-video] [--speed 2.5]
"""
import argparse
import csv
import json
import logging
import os
import sys
import time

import dill
import matplotlib
import numpy as np
import torch
from torch.func import jacrev

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, ROOT)

from kpwm_module.utils.wmr.plant import TB3Plant  # noqa: E402
from kpwm_module.utils.wmr.references import REFERENCES  # noqa: E402
from kpwm_module.utils.wmr.replay import render_run  # noqa: E402

MODEL_FILE = os.path.join(ROOT, "trained_models", "tb3_burger", "tb3_burger_EM_trained.pkl")
OUT_DIR = os.path.join(ROOT, "results", "tb3_burger_mppi")
SHAPES = ("3-lobe", "Five-lobe", "Circle")
SEEDS = (0, 1, 2, 3, 4)
log = logging.getLogger("tb3_mppi")
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
STRIDE, CONTEXT = 5, 8
MPPI_CFG = dict(horizon=20, samples=512, sigma_v=0.05, sigma_w=0.3, alpha=0.85,
                q_p=100.0, q_h=1.0, q_du=0.5, lambda_a=0.01, lambda_unc=0.001,
                gamma=0.98, temperature=0.05, v_max=0.22, w_max=2.84)


def to_y(p):
    return np.array([p[0], p[1], np.cos(p[2]), np.sin(p[2])])


class KPWMBelief:
    """Trained K-PWM: bilinear transition, decoder and the EKF belief over a measurement window."""

    def __init__(self, path, context):
        with open(path, "rb") as f:
            saved = dill.load(f)
        WM = saved["model"]
        self.dt, self.context = float(saved["dt"]), context
        self.mlp = WM.MLP.float().eval()
        self.jac = jacrev(self.mlp.forward)
        self.V = WM.V_matrices.detach().float().to(DEV)
        self.Sig_w = WM.Sig_w.detach().double().to(DEV)
        self.Sig_v = WM.Sig_v.detach().double().to(DEV)
        self.Sig_w_f = self.Sig_w.float()
        self.mu0 = WM.mu_0.detach().double().to(DEV).view(-1)
        self.Sig0 = WM.Sig_0.detach().double().to(DEV)
        self.nz = self.mu0.numel()
        self.I = torch.eye(self.nz, device=DEV)

    def transition(self, u):
        M = torch.einsum("...i,ijk->...jk", u * self.dt, self.V)
        return M[..., 1:, 1:] + self.I, M[..., 1:, 0]

    def step(self, z, u):
        A, b = self.transition(u)
        return torch.einsum("sjk,sk->sj", A, z) + b

    @torch.no_grad()
    def belief(self, y_hist, u_hist):
        C = self.context
        Yw = np.asarray(y_hist[-C:], dtype=np.float64).copy()
        Uw = np.asarray(u_hist[-(C - 1):], dtype=np.float64)
        off = Yw[0, :2].copy()
        Yw[:, :2] -= off
        dd = torch.float64
        Y = torch.as_tensor(Yw, dtype=dd, device=DEV)
        U = torch.as_tensor(Uw, dtype=torch.float32, device=DEV)
        x, P = self.mu0.clone(), self.Sig0.clone()
        eye = torch.eye(self.nz, dtype=dd, device=DEV)
        for k in range(Y.shape[0]):
            H = self.jac(x.float()).to(dd)
            e = Y[k] - self.mlp(x.float()).to(dd)
            S = H @ P @ H.T + self.Sig_v
            K = torch.linalg.solve(0.5 * (S + S.T), H @ P).T
            x = x + K @ e
            IKH = eye - K @ H
            P = IKH @ P @ IKH.T + K @ self.Sig_v @ K.T
            if k < Y.shape[0] - 1:
                A, b = self.transition(U[k])
                A, b = A.double(), b.double()
                x = A @ x + b
                P = A @ P @ A.T + self.Sig_w
        return x.float(), (0.5 * (P + P.T)).float(), torch.tensor(off, dtype=torch.float32, device=DEV)


class MPPI:
    def __init__(self, model, cfg, v_max, seed):
        self.f, self.H, self.S = model, cfg["horizon"], cfg["samples"]
        self.lo = torch.tensor([0.0, -cfg["w_max"]], device=DEV)
        self.hi = torch.tensor([min(cfg["v_max"], v_max), cfg["w_max"]], device=DEV)
        self.scale = self.hi - self.lo
        self.alpha = cfg["alpha"]
        sig = torch.tensor([cfg["sigma_v"], cfg["sigma_w"]], device=DEV)
        self.sig_white = sig / np.sqrt((1 - self.alpha) / (1 + self.alpha))
        self.q_p, self.q_h, self.q_du = cfg["q_p"], cfg["q_h"], cfg["q_du"]
        self.lam_a, self.lam_unc, self.lam = cfg["lambda_a"], cfg["lambda_unc"], cfg["temperature"]
        self.disc = cfg["gamma"] ** torch.arange(self.H, device=DEV, dtype=torch.float32)
        self.u_nom = torch.zeros(self.H, 2, device=DEV)
        self.u_prev = torch.zeros(2, device=DEV)
        self.gen = torch.Generator(device=DEV).manual_seed(seed)

    def noise(self):
        w = torch.randn(self.S, self.H, 2, device=DEV, generator=self.gen) * self.sig_white
        out, prev = torch.empty_like(w), torch.zeros(self.S, 2, device=DEV)
        for t in range(self.H):
            prev = self.alpha * prev + (1 - self.alpha) * w[:, t]
            out[:, t] = prev
        return out

    @torch.no_grad()
    def plan(self, belief, ref):
        mu, Sig, off = belief
        f = self.f
        U = torch.clamp(self.u_nom + self.noise(), self.lo, self.hi)
        L = torch.linalg.cholesky(Sig.double() + 1e-9 * torch.eye(f.nz, dtype=torch.float64, device=DEV)).float()
        z = mu + torch.randn(self.S, f.nz, device=DEV, generator=self.gen) @ L.T
        U1 = torch.cat([torch.ones(self.S, self.H, 1, device=DEV), U], 2)
        Z = []
        for k in range(self.H):
            z = f.step(z, U1[:, k])
            Z.append(z)
        Y = f.mlp(torch.stack(Z, 1).reshape(self.S * self.H, -1)).reshape(self.S, self.H, -1)
        Y = torch.cat([Y[..., :2] + off, Y[..., 2:]], -1)
        A, _ = f.transition(torch.cat([torch.ones(self.H, 1, device=DEV), self.u_nom], 1))
        P, tr = Sig, []
        for k in range(self.H):
            P = A[k] @ P @ A[k].T + f.Sig_w_f
            tr.append(torch.trace(P))
        unc = self.lam_unc * torch.stack(tr)
        ep = ((Y[..., :2] - ref[:, :2]) ** 2).sum(-1)
        eh = ((Y[..., 2:4] - ref[:, 2:4]) ** 2).sum(-1)
        Up = torch.cat([self.u_prev.expand(self.S, 1, 2), U[:, :-1]], 1)
        du = (((U - Up) / self.scale) ** 2).sum(-1)
        c = self.q_p * ep + self.q_h * eh + self.q_du * du + self.lam_a * (U ** 2).sum(-1) + unc
        J = torch.nan_to_num((c * self.disc).sum(1), nan=1e12, posinf=1e12)
        w = torch.softmax(-((J - J.min()) / (J.std() + 1e-6)) / self.lam, 0)
        plan = (w[:, None, None] * U).sum(0)
        u = plan[0].clone()
        self.u_prev = u
        self.u_nom = torch.cat([plan[1:], plan[-1:]], 0)
        return u.cpu().numpy()


def run(model, ref, seed):
    """One closed-loop lap. model: KPWMBelief (stateless, shared across runs)."""
    plant = TB3Plant(model.dt, seed=seed)
    ctrl = MPPI(model, MPPI_CFG, plant.v_max, seed)
    H = MPPI_CFG["horizon"]
    Yref = np.stack([to_y(p) for p in ref])
    Yref = torch.tensor(np.concatenate([Yref, np.repeat(Yref[-1:], H, 0)]), dtype=torch.float32, device=DEV)
    plant.reset(*ref[0])
    p_true, p_noisy = plant.observe()
    y_hist = [to_y(p_noisy)] * CONTEXT
    u_hist = [np.array([1.0, 0.0, 0.0])] * CONTEXT
    poses, meas, cmds, step_s = [p_true], [to_y(p_noisy)], [], []
    qpos = [plant.d.qpos.copy()]
    for k in range(len(ref) - 1):
        t0 = time.perf_counter()
        u = ctrl.plan(model.belief(y_hist, u_hist), Yref[k + 1:k + 1 + H])
        step_s.append(time.perf_counter() - t0)
        plant.step(float(u[0]), float(u[1]))
        p_true, p_noisy = plant.observe()
        poses.append(p_true)
        qpos.append(plant.d.qpos.copy())
        meas.append(to_y(p_noisy))
        cmds.append(u)
        y_hist.append(meas[-1])
        u_hist.append(np.array([1.0, u[0], u[1]]))
    poses = np.array(poses)
    return dict(t=np.arange(len(poses)) * model.dt, pose=poses, meas=np.array(meas), cmd=np.array(cmds),
                ref=ref[:len(poses)], step_s=np.array(step_s), qpos=np.array(qpos), seed=seed)


def metrics(r):
    pe = np.linalg.norm(r["pose"][:, :2] - r["ref"][:, :2], axis=1)
    he = np.degrees(np.abs(np.angle(np.exp(1j * (r["pose"][:, 2] - r["ref"][:, 2])))))
    return {"pos_rmse_m": float(np.sqrt(np.mean(pe ** 2))), "pos_max_m": float(pe.max()),
            "heading_rmse_deg": float(np.sqrt(np.mean(he ** 2))),
            "step_ms_mean": float(1e3 * r["step_s"][5:].mean())}


def plot(results, path, title):
    """results: {panel title: (run, metrics)}."""
    fig, axs = plt.subplots(1, len(results), figsize=(4.6 * len(results), 5.2), squeeze=False)
    for ax, (name, (r, m)) in zip(axs[0], results.items()):
        ax.scatter(r["meas"][:, 0], r["meas"][:, 1], s=3, color="#898781", alpha=0.35, lw=0,
                   label="noisy measurements")
        ax.plot(r["ref"][:, 0], r["ref"][:, 1], "--", color="#d62728", lw=1.2, label="reference")
        ax.plot(r["pose"][:, 0], r["pose"][:, 1], color="#2aa35a", lw=1.6, label="MPPI + K-PWM, true pose")
        ax.plot(*r["ref"][0, :2], "ko", ms=4)
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
        ax.set(xlabel="x (m)", ylabel="y (m)", title=f"{name}: position RMSE {100 * m['pos_rmse_m']:.1f} cm")
    h, lab = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, fontsize=9, markerscale=3)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_all_seeds(runs, path, title):
    """runs: {shape: {seed: run}}; every seed's true path over the reference, one panel per shape."""
    fig, axs = plt.subplots(1, len(runs), figsize=(4.6 * len(runs), 5.2), squeeze=False)
    cmap = plt.get_cmap("viridis")
    for ax, (shape, by_seed) in zip(axs[0], runs.items()):
        r0 = next(iter(by_seed.values()))
        ax.plot(r0["ref"][:, 0], r0["ref"][:, 1], "--", color="#d62728", lw=1.4, label="reference", zorder=3)
        for i, (seed, r) in enumerate(by_seed.items()):
            ax.plot(r["pose"][:, 0], r["pose"][:, 1], lw=1.0, alpha=0.8,
                    color=cmap(i / max(1, len(by_seed) - 1)), label=f"seed {seed}")
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
        ax.set(xlabel="x (m)", ylabel="y (m)", title=shape)
        ax.legend(fontsize=7, frameon=False)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _setup_logging(path):
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s  %(message)s", "%H:%M:%S")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(path, mode="w")):
        h.setFormatter(fmt)
        log.addHandler(h)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS),
                   help="Seeds of the measurement noise and of MPPI (default 0 1 2 3 4).")
    p.add_argument("--shapes", nargs="+", default=list(SHAPES), choices=list(REFERENCES),
                   help="References to track (default: all).")
    p.add_argument("--out", default=OUT_DIR, help="Output directory.")
    p.add_argument("--no-video", action="store_true", help="Skip the MuJoCo replay of the best seeds.")
    p.add_argument("--speed", type=float, default=2.5, help="Replay speed relative to real time.")
    p.add_argument("--video-ext", choices=["mp4", "gif"], default="mp4")
    a = p.parse_args()
    run_dir = os.path.join(a.out, "runs")
    os.makedirs(run_dir, exist_ok=True)
    _setup_logging(os.path.join(a.out, "mppi.log"))
    log.info(f"model {MODEL_FILE}, device {DEV}, shapes {a.shapes}, seeds {a.seeds}")
    log.info(f"MPPI {json.dumps(MPPI_CFG)}, context {CONTEXT}, stride {STRIDE}")

    model = KPWMBelief(MODEL_FILE, CONTEXT)
    refs = {shape: REFERENCES[shape]()[:, ::STRIDE].T for shape in a.shapes}
    runs = {shape: {} for shape in a.shapes}
    rows = []
    for seed in a.seeds:
        for shape in a.shapes:
            t0 = time.perf_counter()
            r = run(model, refs[shape], seed)
            m = metrics(r)
            runs[shape][seed] = r
            np.savez(os.path.join(run_dir, f"{shape.lower()}_seed{seed}.npz"), **r)
            rows.append({"shape": shape, "seed": seed, **m, "wall_s": time.perf_counter() - t0})
            log.info(f"{shape:<9} seed {seed}: position RMSE {100 * m['pos_rmse_m']:.2f} cm "
                     f"(max {100 * m['pos_max_m']:.1f}), heading RMSE {m['heading_rmse_deg']:.1f} deg, "
                     f"{m['step_ms_mean']:.1f} ms/step")

    with open(os.path.join(a.out, "metrics.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    keys = ("pos_rmse_m", "pos_max_m", "heading_rmse_deg", "step_ms_mean")
    summary, best = {}, {}
    log.info("summary over seeds (mean +- std):")
    for shape in a.shapes:
        sr = [x for x in rows if x["shape"] == shape]
        summary[shape] = {k: {"mean": float(np.mean([x[k] for x in sr])), "std": float(np.std([x[k] for x in sr]))}
                          for k in keys}
        best[shape] = int(min(sr, key=lambda x: x["pos_rmse_m"])["seed"])
        s = summary[shape]
        log.info(f"  {shape:<9} position RMSE {100 * s['pos_rmse_m']['mean']:.2f} +- "
                 f"{100 * s['pos_rmse_m']['std']:.2f} cm, heading RMSE {s['heading_rmse_deg']['mean']:.1f} +- "
                 f"{s['heading_rmse_deg']['std']:.1f} deg; best seed {best[shape]}")
    with open(os.path.join(a.out, "metrics.json"), "w") as f:
        json.dump({"mppi": MPPI_CFG, "context": CONTEXT, "stride": STRIDE, "seeds": a.seeds,
                   "runs": rows, "summary": summary, "best_seed": best}, f, indent=1)

    title = f"MPPI ({MPPI_CFG['samples']} rollouts) + K-PWM, MuJoCo TurtleBot3 Burger, noisy pose"
    plot({f"{s} (seed {best[s]})": (runs[s][best[s]], metrics(runs[s][best[s]])) for s in a.shapes},
         os.path.join(a.out, "tracking_xy_best.png"), title + "; best seed per reference")
    plot_all_seeds(runs, os.path.join(a.out, "tracking_xy_all_seeds.png"), title + f"; seeds {a.seeds}")

    if not a.no_video:
        for shape in a.shapes:
            out = os.path.join(a.out, f"{shape.lower()}_best_seed{best[shape]}.{a.video_ext}")
            path = render_run(runs[shape][best[shape]], out, speed=a.speed, title=f"{shape} seed {best[shape]}")
            log.info(f"replay saved: {path}")
    log.info(f"results in {a.out}")


if __name__ == "__main__":
    main()
