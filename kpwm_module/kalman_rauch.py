"""EKF / Rauch smoother for the GECM world model."""

import torch
from torch.func import jacrev, vmap








def _sym(M):
    return 0.5 * (M + M.mT)


def _sym_solve(S, B, jitter_init=1e-10, max_tries=8):
    """Return ``S^-1 B`` for symmetric ``S``, batched over leading dims."""
    out_dtype = B.dtype
    Sd, Bd = _sym(S).double(), B.double()
    eye = torch.eye(Sd.shape[-1], device=Sd.device, dtype=Sd.dtype)

    jitter = 0.0
    for _ in range(max_tries):
        cand = Sd if jitter == 0.0 else Sd + jitter * eye
        L, info = torch.linalg.cholesky_ex(cand)
        if int(info.max()) == 0:
            return torch.cholesky_solve(Bd, L).to(out_dtype)
        jitter = jitter_init if jitter == 0.0 else jitter * 10.0

    return (torch.linalg.pinv(Sd) @ Bd).to(out_dtype)


def _observation_fns(C, h):
    """Return ``(jac_fn, mean_fn)`` operating on a batch of states ``(B, z)``."""
    if torch.is_tensor(C):
        Cm = C

        def jac_fn(x):
            return Cm.expand(x.shape[0], *Cm.shape)

        if callable(h):
            return jac_fn, h

        hv = h

        def mean_fn(x):
            return x @ Cm.T + hv

        return jac_fn, mean_fn

    if not callable(h):
        raise TypeError(
            "With a callable Jacobian C, h must be the corresponding forward "
            "function (KPWM passes MLP.get_forward_method())."
        )
    return vmap(jacrev(h)), h


def _auto_chunk(n_traj, n_t, dim_z, internal_dtype, budget_bytes=512 * 1024 ** 2):
    """Trajectories per batch, so the float64 working set stays bounded."""
    itemsize = torch.finfo(internal_dtype).bits // 8
    per_traj = 4 * n_t * dim_z * dim_z * itemsize
    if per_traj <= 0:
        return n_traj
    return max(1, min(n_traj, int(budget_bytes // per_traj)))


@torch.no_grad()
def Kalman_Rauch_Step(y_data, U_matrices, C, h, Sig_w, Sig_v, mu_0, Sig_0,
                      internal_dtype=torch.float64, chunk_size=None, filter_only=False):
    """Forward (Kalman) and backward (Rauch) passes over all trajectories."""
    n_traj, n_t, _ = y_data.shape
    dim_z = mu_0.shape[0]
    device = y_data.device
    out_dtype = y_data.dtype
    dtype = internal_dtype

    if chunk_size is None:
        chunk_size = _auto_chunk(n_traj, n_t, dim_z, dtype)

    if chunk_size < n_traj:
        muhats = torch.empty((n_traj, n_t, dim_z), dtype=out_dtype, device=device)
        Sighats_kk = torch.empty((n_traj, n_t, dim_z, dim_z), dtype=out_dtype, device=device)
        Sighats_kkp1 = (None if filter_only else
                        torch.empty((n_traj, n_t - 1, dim_z, dim_z), dtype=out_dtype, device=device))
        for start in range(0, n_traj, chunk_size):
            stop = min(start + chunk_size, n_traj)
            res = Kalman_Rauch_Step(
                y_data[start:stop], U_matrices[start:stop], C, h,
                Sig_w, Sig_v, mu_0, Sig_0,
                internal_dtype=dtype, chunk_size=stop - start, filter_only=filter_only,
            )
            muhats[start:stop] = res[0]
            Sighats_kk[start:stop] = res[1]
            if not filter_only:
                Sighats_kkp1[start:stop] = res[2]
            del res
        if filter_only:
            return muhats, Sighats_kk
        return muhats, Sighats_kk, Sighats_kkp1

    _needs_cast = not torch.is_tensor(C)
    _mod_dtype = out_dtype

    y_data = y_data.to(dtype)
    U_matrices = U_matrices.to(device=device, dtype=dtype)
    Sig_w, Sig_v = Sig_w.to(device=device, dtype=dtype), Sig_v.to(device=device, dtype=dtype)
    mu_0 = mu_0.detach().to(device=device, dtype=dtype)
    Sig_0 = Sig_0.to(device=device, dtype=dtype)
    if torch.is_tensor(C):
        C = C.to(device=device, dtype=dtype)
    if torch.is_tensor(h):
        h = h.to(device=device, dtype=dtype)

    _jac_raw, _mean_raw = _observation_fns(C, h)

    if _needs_cast:
        def jac_fn(x):
            return _jac_raw(x.to(_mod_dtype)).to(dtype)

        def mean_fn(x):
            return _mean_raw(x.to(_mod_dtype)).to(dtype)
    else:
        jac_fn, mean_fn = _jac_raw, _mean_raw

    muhats_f = torch.empty((n_traj, n_t, dim_z), dtype=dtype, device=device)
    Sighats_f = torch.empty((n_traj, n_t, dim_z, dim_z), dtype=dtype, device=device)
    Sighats_pred = torch.empty((n_traj, n_t - 1, dim_z, dim_z), dtype=dtype, device=device)

    x0 = mu_0.unsqueeze(0)
    Jh0 = jac_fn(x0)[0]
    H0 = mean_fn(x0)[0]

    S0 = _sym(Sig_v + Jh0 @ Sig_0 @ Jh0.T)
    K0 = _sym_solve(S0, (Sig_0 @ Jh0.T).mT).mT
    muhats_f[:, 0, :] = mu_0 + (y_data[:, 0, :] - H0) @ K0.mT
    Sighats_f[:, 0, :, :] = _sym(Sig_0 - K0 @ Jh0 @ Sig_0)

    for k in range(1, n_t):
        A = U_matrices[:, k - 1, 1:, 1:]
        b = U_matrices[:, k - 1, 1:, 0]

        mu_pred = torch.einsum("jab,jb->ja", A, muhats_f[:, k - 1, :]) + b
        Sig_pred = _sym(Sig_w + A @ Sighats_f[:, k - 1, :, :] @ A.mT)

        Jh = jac_fn(mu_pred)
        Hx = mean_fn(mu_pred)

        S = _sym(Sig_v + Jh @ Sig_pred @ Jh.mT)
        K = _sym_solve(S, (Sig_pred @ Jh.mT).mT).mT

        innov = y_data[:, k, :] - Hx
        muhats_f[:, k, :] = mu_pred + torch.einsum("jab,jb->ja", K, innov)
        Sighats_f[:, k, :, :] = _sym(Sig_pred - K @ Jh @ Sig_pred)
        Sighats_pred[:, k - 1, :, :] = Sig_pred

    if filter_only:
        return muhats_f.to(out_dtype), Sighats_f.to(out_dtype)

    muhats = torch.empty_like(muhats_f)
    Sighats_kk = torch.empty_like(Sighats_f)
    Sighats_kkp1 = torch.empty((n_traj, n_t - 1, dim_z, dim_z), dtype=dtype, device=device)

    muhats[:, n_t - 1, :] = muhats_f[:, n_t - 1, :]
    Sighats_kk[:, n_t - 1, :, :] = Sighats_f[:, n_t - 1, :, :]

    for k in range(n_t - 2, -1, -1):
        A = U_matrices[:, k, 1:, 1:]
        b = U_matrices[:, k, 1:, 0]

        J_k = Sighats_f[:, k, :, :] @ _sym_solve(Sighats_pred[:, k, :, :], A).mT

        resid = (muhats[:, k + 1, :]
                 - torch.einsum("jab,jb->ja", A, muhats_f[:, k, :]) - b)
        muhats[:, k, :] = muhats_f[:, k, :] + torch.einsum("jab,jb->ja", J_k, resid)

        Sighats_kkp1[:, k, :, :] = J_k @ Sighats_kk[:, k + 1, :, :]
        Sighats_kk[:, k, :, :] = _sym(
            Sighats_f[:, k, :, :]
            + J_k @ (Sighats_kk[:, k + 1, :, :] - Sighats_pred[:, k, :, :]) @ J_k.mT
        )

    return (muhats.to(out_dtype),
            Sighats_kk.to(out_dtype),
            Sighats_kkp1.to(out_dtype))
