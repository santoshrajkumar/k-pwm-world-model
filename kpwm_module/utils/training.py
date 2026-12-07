import os
import time

import dill
import numpy as np
import torch

_STATE_ATTRS = ("V_matrices", "U_matrices", "Sig_w", "Sig_v", "mu_0", "Sig_0",
                "muhats", "Sighats_kk", "Sighats_kkp1", "EM_iter",
                "LL", "ELBO", "KL", "nn_loss", "nn_val_loss",
                "LL_reg", "ELBO_reg", "penalty")


def _clone(v):
    return v.detach().clone() if torch.is_tensor(v) else v


def _snapshot(WM):
    state = {a: _clone(getattr(WM, a)) for a in _STATE_ATTRS if hasattr(WM, a)}
    state["MLP"] = {k: v.detach().clone() for k, v in WM.MLP.state_dict().items()}
    return state


def _restore(WM, state):
    for a in _STATE_ATTRS:
        if a in state:
            setattr(WM, a, _clone(state[a]))
    WM.MLP.load_state_dict(state["MLP"])
    WM.H = WM.MLP.get_forward_method()
    WM.C = WM.MLP.compute_jacobian()


def _em_step(WM):
    WM.run_EM_step(compute_log_likelihood=True)


def train_kpwm_model(WM, max_iter=200, min_iter=20, patience=10, ll_tol=1e-3,
                     name="model", save_dir="trained_models"):
    """GECM training (Algorithm 1)."""
    def objective():
        return float(WM.LL_reg) if getattr(WM, "reg", None) else float(WM.LL)

    LL_history, ELBO_history, obj_history, iters, iter_times = [], [], [], [], []
    best, best_iter, best_state = -float("inf"), WM.EM_iter, _snapshot(WM)
    since_best, stop_reason = 0, "max_iter"
    while WM.EM_iter < max_iter:
        t0 = time.time()
        _em_step(WM)
        obj = objective()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        iter_times.append(time.time() - t0)
        LL_history.append(float(WM.LL))
        ELBO_history.append(float(WM.ELBO))
        obj_history.append(obj)
        iters.append(WM.EM_iter)
        if not np.isfinite(obj):
            stop_reason = "non-finite log-likelihood"
            break
        if obj > best + ll_tol:
            best, best_iter, best_state, since_best = obj, WM.EM_iter, _snapshot(WM), 0
            mark = "  <- best"
        else:
            since_best += 1
            mark = ""
        print(f"EM iter {WM.EM_iter}: LL - R = {obj:.5e}{mark}  [{iter_times[-1]:.1f} s]")
        if WM.EM_iter >= min_iter and since_best >= patience:
            stop_reason = f"no gain > {ll_tol:g} for {patience} iterations"
            break

    last_iter = WM.EM_iter
    _restore(WM, best_state)
    print(f"stopped at iter {last_iter} ({stop_reason}); best iter {best_iter} ({best:.5e})")
    trained_WM = {
        "model": WM,
        "LL_history": LL_history, "ELBO_history": ELBO_history,
        "train_objective_history": obj_history, "LL_iters": iters,
        "best_iter": best_iter, "best_train_objective": best,
        "last_iter": last_iter, "stop_reason": stop_reason,
        "stop_params": {"patience": patience, "ll_tol": ll_tol, "min_iter": min_iter,
                        "max_iter": max_iter},
        "iter_times_s": iter_times,
        "regularization": getattr(WM, "reg", None),
    }
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, f"{name}_EM_trained.pkl")
    with open(path, "wb") as f:
        dill.dump(trained_WM, f)
    print(f"saved {path}")
    return WM, trained_WM


def to_torch_auto(data, dtype=torch.float32, device=None):
    """Convert numpy arrays / tensors (also inside dicts, lists, tuples) to torch tensors on
    ``device`` (default: CUDA if available)."""
    device = torch.device(device) if device is not None else \
        torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _convert(x):
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(x)
        if isinstance(x, torch.Tensor):
            t = x.to(device=device, dtype=dtype)
            return t.clone() if device.type == "cpu" else t
        if isinstance(x, dict):
            return {k: _convert(v) for k, v in x.items()}
        if isinstance(x, list):
            return [_convert(v) for v in x]
        if isinstance(x, tuple):
            return tuple(_convert(v) for v in x)
        return x

    return _convert(data)
