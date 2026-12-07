"""Train K-PWM on 15 randomly picked runs of the MuJoCo TurtleBot3 Burger data, using the noisy
measurements (GECM, Algorithm 1; no validation data).

    y = (x, y, cos theta, sin theta) of noisy_output,  u = (1, v, omega) (passed to KPWM times dt)
Each run is cut into 10 s windows every 5 s, each recentred at its first measurement.
Reads <repo>/data/tb3_burger_training_data.npy (collect_training_data.py) and saves
<repo>/trained_models/tb3_burger/tb3_burger_EM_trained.pkl.

Usage (from the repository root): python -m kpwm_module.utils.wmr.train_kpwm
"""
import os
import sys
import time

import dill
import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, ROOT)

from kpwm_module import KPWM, KPWM_latent_init, to_torch_auto, train_kpwm_model  # noqa: E402

DATA_FILE = os.path.join(ROOT, "data", "tb3_burger_training_data.npy")
OUT_DIR = os.path.join(ROOT, "trained_models", "tb3_burger")
NAME = "tb3_burger"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_TRAIN, PICK_SEED, SEED = 15, 0, 0
WINDOW, STEP = 100, 50
CFG = dict(q=10, n_selected=10, degree=3, ridge=1e-6, energy_threshold=0.99,
           decoder_hidden_mult=2, n_epochs=1000, lr_rate=1e-2,
           max_iter=200, min_iter=20, patience=10, ll_tol=1e-3,
           reg=dict(fixed_G=1e-3, fixed_w=1e-5, fixed_v=1e-5, fixed_0=1e-5),
           Sig_v_init=1e-2)


def to_y(s):
    return np.stack([s[0], s[1], np.cos(s[2]), np.sin(s[2])], 1)


def build_dataset():
    raw = np.load(DATA_FILE, allow_pickle=True).item()["Sine"]
    ids = sorted(raw, key=int)
    picked = sorted(np.random.default_rng(PICK_SEED).choice(ids, N_TRAIN, replace=False).tolist())
    Ys, Us = [], []
    for r in picked:
        y_run = to_y(raw[r]["noisy_output"])
        u_run = np.concatenate([np.ones((y_run.shape[0] - 1, 1)), raw[r]["vel_cmd"][:, :-1].T], 1)
        for s in range(0, y_run.shape[0] - WINDOW, STEP):
            y = y_run[s:s + WINDOW + 1].copy()
            y[:, :2] -= y[0, :2]
            Ys.append(y)
            Us.append(u_run[s:s + WINDOW])
    return float(raw[ids[0]]["dt"]), picked, np.stack(Ys), np.stack(Us)


def main():
    dt, picked, Ytr, Utr = build_dataset()
    print(f"runs {picked}; Y {Ytr.shape}, U {Utr.shape}, dt {dt} s; device {DEVICE}")
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    t0 = time.time()
    init = KPWM_latent_init(Y_data=Ytr, U_data=Utr, q=CFG["q"], dt=dt)
    V_list = init.init_gen(n_selected=min(CFG["n_selected"], len(Ytr)),
                           energy_threshold=CFG["energy_threshold"], degree=CFG["degree"],
                           ridge=CFG["ridge"], seed=SEED, verbose=False)
    V = to_torch_auto(np.stack(V_list, 0))
    Sig_w, mu_0, Sig_0 = to_torch_auto(init.Sigma_w), to_torch_auto(init.mu_0), to_torch_auto(init.Sigma_0)
    Y, U = to_torch_auto(Ytr).contiguous(), to_torch_auto(Utr).contiguous()
    z_dim, y_dim = Sig_w.shape[0], Y.shape[2]
    hidden = [int(round(CFG["decoder_hidden_mult"] * z_dim))]
    print(f"z_dim {z_dim}, decoder hidden {hidden}")

    WM = KPWM(Y, U * dt, V, torch.zeros((y_dim, z_dim), device=DEVICE), torch.zeros(y_dim, device=DEVICE),
              Sig_w=Sig_w, Sig_v=CFG["Sig_v_init"] * torch.eye(y_dim, device=DEVICE), mu_0=mu_0, Sig_0=Sig_0,
              decoder_input_dim=z_dim, decoder_hidden_dims=hidden, decoder_output_dim=y_dim,
              n_epochs=CFG["n_epochs"], lr_rate=CFG["lr_rate"], compute_log_likelihood=True)
    WM.set_regularization(ridge_G=1e-3, ridge_w=0.0, ridge_0=1e-2, ridge_v=0.0, **CFG["reg"])
    WM, out = train_kpwm_model(WM, max_iter=CFG["max_iter"], min_iter=CFG["min_iter"],
                               patience=CFG["patience"], ll_tol=CFG["ll_tol"], name=NAME, save_dir=OUT_DIR)
    print(f"best iter {out['best_iter']} of {out['last_iter']}, {(time.time() - t0) / 60:.1f} min")

    out.update({"dt": dt, "train_runs": picked, "settings": {**CFG, "z_dim": z_dim, "decoder_hidden": hidden}})
    with open(os.path.join(OUT_DIR, f"{NAME}_EM_trained.pkl"), "wb") as f:
        dill.dump(out, f)

    print(f"saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
