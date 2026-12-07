import torch
import numpy as np
from typing import Optional, Tuple, Union
from torch.func import jacrev, vmap
from .kalman_rauch import Kalman_Rauch_Step
from .nn_decoder import DecoderMLP, train_decoder




def _floor_eigenvalues(S, gamma):
    """Eigenvalue floor: U diag(max(lambda_i, gamma)) U^T of the symmetrized S, computed in
    float64 and returned in S's dtype. Gives S >= gamma I. For the Gaussian covariance
    M-step (maximize -log|S| - tr(S^-1 S_hat)) this is the exact maximizer under the
    constraint S >= gamma I."""
    S64 = S.detach().double()
    S64 = 0.5 * (S64 + S64.mT)
    evals, evecs = torch.linalg.eigh(S64)
    out = (evecs * evals.clamp_min(float(gamma)).unsqueeze(-2)) @ evecs.mT
    return (0.5 * (out + out.mT)).to(S.dtype)




def _get_model_dtype(C, fallback_dtype):
    if callable(C) and hasattr(C, "parameters"):
        try:
            return next(C.parameters()).dtype
        except StopIteration:
            return fallback_dtype
    return fallback_dtype







def _batched_symmetric(M):
    """Symmetrise with a batch-safe transpose (``_make_symmetric`` is 2-D only)."""
    return 0.5 * (M + M.mT)


def _safe_cholesky_relative(S, rel_jitter=1e-12, max_tries=10):
    """Batched Cholesky; adds jitter only if the plain factorization fails."""
    S = _batched_symmetric(S)
    eye = torch.eye(S.shape[-1], device=S.device, dtype=S.dtype)
    scale = torch.diagonal(S, dim1=-2, dim2=-1).abs().amax(-1).clamp_min(1e-30)
    scale = scale.reshape(*S.shape[:-2], 1, 1)

    jitter = 0.0
    for _ in range(max_tries):
        cand = S if jitter == 0.0 else S + (jitter * scale) * eye
        L, info = torch.linalg.cholesky_ex(cand)
        if int(info.max()) == 0:
            return L
        jitter = rel_jitter if jitter == 0.0 else jitter * 100.0

    evals, evecs = torch.linalg.eigh(S)
    evals = torch.maximum(evals, evals.abs().amax(-1, keepdim=True) * 1e-10)
    return torch.linalg.cholesky(
        _batched_symmetric(evecs @ torch.diag_embed(evals) @ evecs.mT)
    )


def _logdet_chol(L):
    """log|S| from its Cholesky factor (batched)."""
    return 2.0 * torch.log(torch.diagonal(L, dim1=-2, dim2=-1).clamp_min(1e-300)).sum(-1)


def _observation_model(C, h, forward_fn, model_dtype):
    """Return ``(mean_fn, jac_fn)`` acting on batches of states ``(B, z)``."""
    if forward_fn is not None:
        jac = vmap(jacrev(forward_fn))

        def mean_fn(x):
            return forward_fn(x.to(model_dtype)).to(torch.float64)

        def jac_fn(x):
            return jac(x.to(model_dtype)).to(torch.float64)

        return mean_fn, jac_fn

    if torch.is_tensor(C):
        Cm = C.to(torch.float64)
        hv = (h.to(device=Cm.device, dtype=torch.float64).view(-1)
              if torch.is_tensor(h) else float(h))

        def mean_fn(x):
            return x.to(torch.float64) @ Cm.T + hv

        def jac_fn(x):
            return Cm.expand(x.shape[0], *Cm.shape)

        return mean_fn, jac_fn

    if callable(h):
        jac = vmap(jacrev(h))

        def mean_fn(x):
            return h(x.to(model_dtype)).to(torch.float64)

        def jac_fn(x):
            return jac(x.to(model_dtype)).to(torch.float64)

        return mean_fn, jac_fn

    raise TypeError(
        "Observation map is ambiguous: with a callable Jacobian C, pass the "
        "decoder forward map as forward_fn (KPWM passes MLP.forward). Using "
        "C(x) x + h instead would drop the decoder's bias terms."
    )




@torch.no_grad()
def _compute_log_likelihood_kalman(y_data, U_matrices, Sig_w, C, h, Sig_v,
                                   mu_0, Sig_0, jitter_init=1e-5,
                                   chunk_size=8, return_per_traj=False,
                                   forward_fn=None):
    """``log p(Y)`` by the extended-Kalman prediction-error decomposition."""
    device = y_data.device
    dtype = torch.float64
    n_traj, n_t, y_dim = y_data.shape
    z_dim = mu_0.shape[0]

    model_dtype = _get_model_dtype(C, y_data.dtype)
    if forward_fn is not None:
        try:
            model_dtype = next(forward_fn.__self__.parameters()).dtype
        except (AttributeError, StopIteration):
            pass
    mean_fn, jac_fn = _observation_model(C, h, forward_fn, model_dtype)

    y_all = y_data.to(dtype)
    U_all = U_matrices.to(device=device, dtype=dtype)
    Sig_w = Sig_w.to(device=device, dtype=dtype)
    Sig_v = Sig_v.to(device=device, dtype=dtype)
    Sig_0 = Sig_0.to(device=device, dtype=dtype)
    mu_0 = mu_0.detach().to(device=device, dtype=dtype).view(-1)

    log_2pi = float(np.log(2.0 * np.pi))
    per_traj = torch.zeros(n_traj, device=device, dtype=dtype)
    eye_z = torch.eye(z_dim, device=device, dtype=dtype)

    chunk_size = chunk_size or n_traj
    for start in range(0, n_traj, chunk_size):
        stop = min(start + chunk_size, n_traj)
        B = stop - start
        U = U_all[start:stop]
        Y = y_all[start:stop]

        ll = torch.zeros(B, device=device, dtype=dtype)
        x_pred = mu_0.expand(B, -1).contiguous()
        P_pred = Sig_0.expand(B, -1, -1).contiguous()

        for k in range(n_t):
            C_k = jac_fn(x_pred)
            err = Y[:, k] - mean_fn(x_pred)
            S = _batched_symmetric(C_k @ P_pred @ C_k.mT + Sig_v)

            L = _safe_cholesky_relative(S)
            v = torch.linalg.solve_triangular(L, err.unsqueeze(-1), upper=False)
            ll = ll - 0.5 * (y_dim * log_2pi + _logdet_chol(L) + (v ** 2).sum((-2, -1)))

            K = torch.cholesky_solve((P_pred @ C_k.mT).mT, L).mT
            x_filt = x_pred + torch.einsum("jab,jb->ja", K, err)
            ImKC = eye_z - K @ C_k
            P_filt = _batched_symmetric(ImKC @ P_pred @ ImKC.mT + K @ Sig_v @ K.mT)

            if k < n_t - 1:
                A = U[:, k, 1:, 1:]
                x_pred = torch.einsum("jab,jb->ja", A, x_filt) + U[:, k, 1:, 0]
                P_pred = _batched_symmetric(A @ P_filt @ A.mT + Sig_w)

        per_traj[start:stop] = ll

    if return_per_traj:
        return per_traj

    N = float(n_traj * n_t * y_dim)
    total = per_traj.sum() / N
    out_dtype = _get_model_dtype(C, y_data.dtype)
    nan = torch.full((), float("nan"), device=device, dtype=out_dtype)
    return total.to(out_dtype), total.to(out_dtype), nan




@torch.no_grad()
def _compute_elbo_smoother(y_data, U_matrices, Sig_w, Sig_v, mu_0, Sig_0,
                           muhats, Sighats_kk, Sighats_kkp1, C=None, h=None,
                           forward_fn=None, chunk_size=8, return_per_traj=False,
                           n_samples=0, generator=None):
    """ELBO of the smoother's posterior q, in one pass over time."""
    device = y_data.device
    dtype = torch.float64
    n_traj, n_t, y_dim = y_data.shape
    z_dim = muhats.shape[-1]

    model_dtype = _get_model_dtype(C, y_data.dtype)
    if forward_fn is not None:
        try:
            model_dtype = next(forward_fn.__self__.parameters()).dtype
        except (AttributeError, StopIteration):
            pass
    mean_fn, jac_fn = _observation_model(C, h, forward_fn, model_dtype)

    f64 = dict(device=device, dtype=dtype)
    Sig_w, Sig_v, Sig_0 = Sig_w.to(**f64), Sig_v.to(**f64), Sig_0.to(**f64)
    mu_0 = mu_0.detach().to(**f64).view(-1)
    log_2pi = float(np.log(2.0 * np.pi))

    L_v = _safe_cholesky_relative(Sig_w)
    L_w = _safe_cholesky_relative(Sig_v)
    L_0 = _safe_cholesky_relative(Sig_0)
    logdet_v, logdet_w, logdet_0 = _logdet_chol(L_v), _logdet_chol(L_w), _logdet_chol(L_0)

    per_traj = torch.zeros(n_traj, **f64)
    chunk_size = chunk_size or n_traj
    for start in range(0, n_traj, chunk_size):
        sl = slice(start, min(start + chunk_size, n_traj))
        Y = y_data[sl].to(**f64)
        U = U_matrices[sl].to(**f64)
        m = muhats[sl].detach().to(**f64)
        P = _batched_symmetric(Sighats_kk[sl].detach().to(**f64))
        Sx = Sighats_kkp1[sl].detach().to(**f64)
        B = m.shape[0]

        e0 = (m[:, 0] - mu_0).unsqueeze(-1)
        M0 = P[:, 0] + e0 @ e0.mT
        term0 = -0.5 * (z_dim * log_2pi + logdet_0
                        + torch.diagonal(torch.cholesky_solve(M0, L_0),
                                         dim1=-2, dim2=-1).sum(-1))

        trans = torch.zeros(B, **f64)
        if n_t > 1:
            A = U[:, :, 1:, 1:]
            b = U[:, :, 1:, 0]
            e = m[:, 1:] - torch.einsum("bkij,bkj->bki", A, m[:, :-1]) - b
            AS = A @ Sx
            Mt = (P[:, 1:] - AS - AS.mT + A @ P[:, :-1] @ A.mT
                  + e.unsqueeze(-1) @ e.unsqueeze(-2)).sum(1)
            trans = -0.5 * ((n_t - 1) * (z_dim * log_2pi + logdet_v)
                            + torch.diagonal(torch.cholesky_solve(Mt, L_v),
                                             dim1=-2, dim2=-1).sum(-1))

        flat = m.reshape(-1, z_dim)
        Yf = Y.reshape(-1, y_dim)
        Pf = P.reshape(-1, z_dim, z_dim)
        if n_samples > 0:
            ev, evec = torch.linalg.eigh(Pf)
            root = evec * ev.clamp_min(0.0).sqrt().unsqueeze(-2)
            Mo_flat = torch.zeros(flat.shape[0], y_dim, y_dim, **f64)
            for _ in range(n_samples):
                eps = torch.randn(flat.shape, generator=generator, **f64)
                r = Yf - mean_fn(flat + torch.einsum("nij,nj->ni", root, eps))
                Mo_flat += r.unsqueeze(-1) @ r.unsqueeze(-2)
            Mo = (Mo_flat / n_samples).reshape(B, n_t, y_dim, y_dim).sum(1)
        else:
            Cm = jac_fn(flat)
            r = Yf - mean_fn(flat)
            Mo = (r.unsqueeze(-1) @ r.unsqueeze(-2) + Cm @ Pf @ Cm.mT).reshape(B, n_t, y_dim, y_dim).sum(1)
        obs = -0.5 * (n_t * (y_dim * log_2pi + logdet_w)
                      + torch.diagonal(torch.cholesky_solve(Mo, L_w),
                                       dim1=-2, dim2=-1).sum(-1))

        ent_logdet = _logdet_chol(_safe_cholesky_relative(P[:, 0]))
        if n_t > 1:
            Lp = _safe_cholesky_relative(P[:, :-1])
            cond = _batched_symmetric(P[:, 1:] - Sx.mT @ torch.cholesky_solve(Sx, Lp))
            ent_logdet = ent_logdet + _logdet_chol(_safe_cholesky_relative(cond)).sum(-1)
        entropy = 0.5 * (n_t * z_dim * (log_2pi + 1.0) + ent_logdet)

        per_traj[sl] = term0 + trans + obs + entropy

    if return_per_traj:
        return per_traj
    return per_traj.sum() / float(n_traj * n_t * y_dim)



def _compute_explicit_evolution_matrices(u_data: torch.Tensor, V_matrices: torch.Tensor) -> torch.Tensor:
    """Helper function for computing evolution matrices from linear combinations of
    generators using first-order explicit Euler approximation."""
    if u_data.dtype != torch.float32 or V_matrices.dtype != torch.float32:
        raise TypeError('u_data and V_matrices must be of dtype torch.float32')
    if u_data.ndim != 3 or V_matrices.ndim != 3:
        raise ValueError('u_data and V_matrices must be 3D tensors')
    if V_matrices.shape[1] != V_matrices.shape[2]:
        raise ValueError('V_matrices must have shape (num_inputs, num_states, num_states)')
    (num_traj, len_traj_minus1, num_inputs) = u_data.shape
    num_states = V_matrices.shape[1]
    device = V_matrices.device
    U_matrices = torch.zeros((num_traj, len_traj_minus1, num_states, num_states), dtype=torch.float32, device=device)
    eye = torch.eye(num_states, dtype=torch.float32, device=device)
    for j in range(num_traj):
        for k in range(len_traj_minus1):
            U_matrices[j, k] = eye.clone()
            for i in range(num_inputs):
                U_matrices[j, k] += u_data[j, k, i] * V_matrices[i]
    return U_matrices

def _optimize_initial_condition(muhats: torch.Tensor, Sighats_kk: torch.Tensor):
    """Optimize the prior distribution for the latent state's initial condition during the
    maximization or M-step of the EM algorithm."""
    n_traj = muhats.shape[0]
    device = muhats.device
    mu_0 = torch.sum(muhats[:, 0, :], dim=0) / n_traj
    Sig_0 = torch.zeros((Sighats_kk.shape[2], Sighats_kk.shape[3]), dtype=Sighats_kk.dtype, device=device)
    for j in range(n_traj):
        Sig_0 += (Sighats_kk[j, 0, :, :] + torch.outer(muhats[j, 0, :] - mu_0, muhats[j, 0, :] - mu_0)) / n_traj
    return (mu_0, Sig_0)

def _optimize_observation_map(y_data: torch.Tensor, muhats: torch.Tensor, Sighats_kk: torch.Tensor, decoder_model, n_epochs, lr_rate, loss, val_loss):
    """Optimize the observation map and observation noise covariance during the maximization
    or M-step of the EM algorithm."""
    n_traj = y_data.shape[0]
    n_t = y_data.shape[1]
    if loss > 1e-06 and val_loss > 1e-06:
        x = muhats.detach()
        y = y_data.detach()
        (decoder_model, loss, val_loss) = train_decoder(decoder_model, x, y, num_epochs=n_epochs, learning_rate=lr_rate, print_every=500)
    else:
        print('Decoder optimization skipped !!!')
    H = decoder_model.get_forward_method()
    Jh = decoder_model.compute_jacobian()
    Sig_v = torch.zeros((y_data.shape[2], y_data.shape[2]), dtype=y_data.dtype, device=y_data.device)
    for j in range(n_traj):
        for k in range(n_t):
            with torch.enable_grad():
                x = muhats[j, k, :].detach().requires_grad_()
                y_pred = H(x)
                Jh_curr = Jh(x)
                err = y_data[j, k, :] - y_pred
                Jh_curr_detached = Jh_curr.detach()
                err_detached = err.detach()
            with torch.no_grad():
                Sig_v += Jh_curr_detached @ Sighats_kk[j, k, :, :] @ Jh_curr_detached.T + torch.outer(err_detached, err_detached)
            del x, y_pred, Jh_curr, err, Jh_curr_detached, err_detached
    Sig_v /= n_traj * n_t
    return (decoder_model, Sig_v, loss, val_loss)





def _euler_generator_stats(u_data, muhats, Sighats_kk, Sighats_kkp1):
    """Sufficient statistics of the closed-form generator CM-step."""
    n_traj = u_data.shape[0]
    n_t = u_data.shape[1]
    u_dim = u_data.shape[2]
    z_dim = muhats.shape[2]
    device = u_data.device
    G = torch.zeros((u_dim * (z_dim + 1), u_dim * (z_dim + 1)), dtype=u_data.dtype, device=device)
    T = torch.zeros((z_dim, u_dim * (z_dim + 1)), dtype=u_data.dtype, device=device)
    for j in range(n_traj):
        for k in range(n_t):
            G_k = torch.zeros((z_dim + 1, z_dim + 1), dtype=u_data.dtype, device=device)
            G_k[0, 0] = 1.0
            G_k[0, 1:] = muhats[j, k, :]
            G_k[1:, 0] = muhats[j, k, :]
            G_k[1:, 1:] = Sighats_kk[j, k, :, :] + torch.outer(muhats[j, k, :], muhats[j, k, :])
            H_k = torch.zeros((z_dim, z_dim + 1), dtype=u_data.dtype, device=device)
            H_k[:, 0] = muhats[j, k + 1, :] - muhats[j, k, :]
            H_k[:, 1:] = Sighats_kkp1[j, k, :, :] - Sighats_kk[j, k, :, :] + torch.outer(muhats[j, k + 1, :] - muhats[j, k, :], muhats[j, k, :])
            G += torch.kron(torch.outer(u_data[j, k, :], u_data[j, k, :]), G_k)
            T += torch.kron(u_data[j, k, :], H_k)
    return G, T


def _W_from_V(V):
    """(m, z+1, z+1) generators -> W = [V_1[1:, :], ..., V_m[1:, :]] (z, m(z+1))."""
    return torch.cat([V[i, 1:, :] for i in range(V.shape[0])], dim=1)


def _V_from_W(W, u_dim, z_dim):
    V = torch.zeros((u_dim, z_dim + 1, z_dim + 1), dtype=W.dtype, device=W.device)
    for i in range(u_dim):
        V[i, 1:, :] = W[:, (z_dim + 1) * i:(z_dim + 1) * (i + 1)]
    return V


def _ridge_generator_update(u_data, muhats, Sighats_kk, Sighats_kkp1, gamma_G):
    """Generator CM-step with Otto et al.'s ridge (SIADS 2024, Eqs. 29-31): W = T (G +
    gamma_G I)^{-1}, solved in float64."""
    f64 = torch.float64
    u_dim, z_dim = u_data.shape[2], muhats.shape[2]
    G, T = _euler_generator_stats(u_data, muhats, Sighats_kk, Sighats_kkp1)
    G, T = G.detach().to(f64), T.detach().to(f64)
    G = G + float(gamma_G) * torch.eye(G.shape[0], dtype=f64, device=G.device)
    W = torch.linalg.solve(G, T.T).T
    return _V_from_W(W, u_dim, z_dim).to(u_data.dtype)







def _optimize_process_noise_from_A(U_matrices: torch.Tensor, muhats: torch.Tensor, Sighats_kk: torch.Tensor, Sighats_kkp1: torch.Tensor):
    """Optimize the process noise covariance of the model during the Maximization or M-step
    of the EM algorithm."""
    n_traj = muhats.shape[0]
    n_t = muhats.shape[1]
    z_dim = muhats.shape[2]
    device = muhats.device
    Sig_w = torch.zeros((z_dim, z_dim), dtype=muhats.dtype, device=device)
    for j in range(n_traj):
        for k in range(n_t - 1):
            A = U_matrices[j, k, 1:, 1:]
            b = U_matrices[j, k, 1:, 0]
            AS = torch.matmul(A, Sighats_kkp1[j, k, :, :])
            ASAT = torch.matmul(A, torch.matmul(Sighats_kk[j, k, :, :], A.T))
            err = muhats[j, k + 1, :] - A @ muhats[j, k, :] - b
            Sig_w = Sig_w + Sighats_kk[j, k + 1, :, :] - AS - AS.T + ASAT + torch.outer(err, err)
    Sig_w = Sig_w / (n_traj * (n_t - 1.0))
    return Sig_w


class KPWM(object):
    """Expectation Maximization (EM) algorithm for identifying actuated bilinear latent space
    models from partial observations."""


    def __init__(self, y_data, u_data, V_matrices, C, h, Sig_w, Sig_v, mu_0, Sig_0, decoder_input_dim, decoder_hidden_dims, decoder_output_dim, n_epochs, lr_rate, compute_log_likelihood=False):
        self.device = y_data.device
        self.y_data = y_data.to(self.device)
        self.u_data = u_data.to(self.device)
        self.V_matrices = V_matrices.to(self.device)
        self.h = h.to(self.device) if torch.is_tensor(h) else h
        self.Sig_w = Sig_w.to(self.device)
        self.Sig_v = Sig_v.to(self.device)
        self.mu_0 = mu_0.to(self.device)
        self.Sig_0 = Sig_0.to(self.device)
        self.z_dim = self.V_matrices.shape[2]
        self.u_dim = self.u_data.shape[2]
        self.y_dim = self.y_data.shape[2]
        self.n_t = self.y_data.shape[1]
        if self.mu_0.shape[0] != self.z_dim - 1:
            raise ValueError(f'mu_0 dimension ({self.mu_0.shape[0]}) does not match expected size (z_dim - 1 = {self.z_dim - 1})')
        if decoder_input_dim != self.z_dim - 1:
            print(f'Warning: decoder_input_dim ({decoder_input_dim}) does not match z_dim - 1 ({self.z_dim - 1}). Overriding to {self.z_dim - 1}.')
            decoder_input_dim = self.z_dim - 1
        if decoder_output_dim != self.y_dim:
            print(f'Warning: decoder_output_dim ({decoder_output_dim}) does not match y_dim ({self.y_dim}). Overriding to {self.y_dim}.')
            decoder_output_dim = self.y_dim
        self.MLP = DecoderMLP(input_dim=decoder_input_dim, hidden_dims=decoder_hidden_dims, output_dim=decoder_output_dim).to(self.device)
        self.H = self.MLP.get_forward_method()
        self.C = self.MLP.compute_jacobian()
        self.U_matrices = _compute_explicit_evolution_matrices(self.u_data, self.V_matrices)
        self.n_epochs = n_epochs
        self.lr_rate = lr_rate
        (self.muhats, self.Sighats_kk, self.Sighats_kkp1) = Kalman_Rauch_Step(self.y_data, self.U_matrices,
                                                                              self.C, self.H, self.Sig_w, self.Sig_v,
                                                                              self.mu_0.requires_grad_(), self.Sig_0)
        print('World Model with GECM Initialized !!!!!!!!')
        self.nn_loss = 100
        self.nn_val_loss = 100
        if compute_log_likelihood:
            self.LL, self.ELBO, self.KL = self._log_likelihood()
        self.EM_iter = 0
        self.reg = None



    def set_regularization(self, regularization=True, ridge_G=1e-3, ridge_w=0.0,
                           ridge_0=1e-2, ridge_v=0.0, fixed_G=None, fixed_w=None,
                           fixed_0=None, fixed_v=None):
        """Maximize Otto et al.'s regularized objective L_Q - R in every following M-step,
        with"""
        if not regularization:
            self.reg = None
            return
        opt = lambda v: None if v is None else float(v)
        floor = {k: float(v) for k, v in (("w", fixed_w), ("v", fixed_v), ("0", fixed_0))
                 if v is not None}
        self.reg = dict(ridge_G=float(ridge_G), ridge_w=float(ridge_w),
                        ridge_0=float(ridge_0), ridge_v=float(ridge_v),
                        fixed_G=opt(fixed_G), fixed_w=opt(fixed_w),
                        fixed_0=opt(fixed_0), fixed_v=opt(fixed_v),
                        floor=floor,
                        gamma_G=None,
                        eps_w=0.0 if "w" in floor else None,
                        eps_0=0.0 if "0" in floor else None,
                        eps_v=0.0 if "v" in floor else float(ridge_v),
                        gamma_w=None, gamma_0=None, gamma_v=None, frozen_at_iter=None)
        if floor:
            self._apply_cov_floors()
            (self.muhats, self.Sighats_kk, self.Sighats_kkp1) = Kalman_Rauch_Step(
                self.y_data, self.U_matrices, self.C, self.H, self.Sig_w, self.Sig_v,
                self.mu_0.requires_grad_(), self.Sig_0)
            if getattr(self, "LL", None) is not None:
                self.LL, self.ELBO, self.KL = self._log_likelihood()
            print("\tCovariance eigenvalue floors applied: "
                  + ", ".join(f"gamma_{k} {v:g}" for k, v in floor.items())
                  + " (E-step recomputed)")

    def _apply_cov_floors(self, which=("w", "v", "0")):
        """Eigenvalue-floor the covariances named in ``which`` (subset of w = Sig_w, v =
        Sig_v, 0 = Sig_0) that have a floor set."""
        floor = (getattr(self, "reg", None) or {}).get("floor") or {}
        for k in which:
            if k in floor:
                name = {"w": "Sig_w", "v": "Sig_v", "0": "Sig_0"}[k]
                setattr(self, name, _floor_eigenvalues(getattr(self, name), floor[k]))

    def _freeze_regularization(self):
        """Fix the absolute penalties from the current E-step statistics (called at the first
        regularized M-step)."""
        r = self.reg
        n_traj, n_t = self.y_data.shape[0], self.y_data.shape[1]
        G, _ = _euler_generator_stats(self.u_data, self.muhats, self.Sighats_kk,
                                      self.Sighats_kkp1)
        if r.get("fixed_G") is not None:
            r["gamma_G"] = r["fixed_G"]
        else:
            r["gamma_G"] = r["ridge_G"] * float(torch.diagonal(G).double().mean())
        if "0" in (r.get("floor") or {}):
            r["eps_0"] = 0.0
        else:
            mu = self.muhats.detach().double().reshape(-1, self.muhats.shape[-1])
            lat_var = float(mu.var(dim=0, unbiased=False).mean()
                            + torch.diagonal(self.Sighats_kk.detach().double(), dim1=-2, dim2=-1).mean())
            r["eps_0"] = r["ridge_0"] * lat_var
        r["gamma_0"] = n_traj * r["eps_0"]
        if "w" in (r.get("floor") or {}):
            r["eps_w"] = 0.0
            r["gamma_w"] = 0.0
        r["gamma_v"] = n_traj * n_t * r["eps_v"]
        r["frozen_at_iter"] = int(self.EM_iter) + 1
        fl = r.get("floor") or {}
        w_note = ("eps_w " + (f"{r['eps_w']:.3e}" if r.get("eps_w") is not None
                              else "set from the first Sig_w"))
        print(f"\tRegularization fixed: gamma_G {r['gamma_G']:.3e}, eps_0 {r['eps_0']:.3e}, "
              f"eps_v {r['eps_v']:.3e}, {w_note}"
              + (("; eigenvalue floors " + ", ".join(f"gamma_{k} {v:g}" for k, v in fl.items()))
                 if fl else ""))

    def _regularization_penalty(self):
        """R(P) of set_regularization, in the same units as the summed log-likelihood (0 when
        regularization is off or not yet fixed)."""
        r = getattr(self, "reg", None)
        if not r or r.get("gamma_G") is None:
            return 0.0
        f64 = torch.float64

        def tr_inv(S, B=None):
            S = S.detach().to(f64)
            B = torch.eye(S.shape[0], dtype=f64, device=S.device) if B is None else B
            return float(torch.trace(torch.linalg.solve(S, B)))

        W = _W_from_V(self.V_matrices.detach().to(f64))
        R = r["gamma_G"] * tr_inv(self.Sig_w, (W @ W.T).to(self.Sig_w.device))
        if r.get("gamma_w"):
            R += r["gamma_w"] * tr_inv(self.Sig_w)
        if r.get("gamma_0"):
            R += r["gamma_0"] * tr_inv(self.Sig_0)
        if r.get("gamma_v"):
            R += r["gamma_v"] * tr_inv(self.Sig_v)
        return 0.5 * R

    def _log_likelihood(self):
        """Return ``(LL, ELBO, KL)``, each per datum (divided by n_traj*n_t*y_dim)."""
        args = (self.y_data, self.U_matrices, self.Sig_w, self.C, self.h,
                self.Sig_v, self.mu_0.detach(), self.Sig_0)
        LL = _compute_log_likelihood_kalman(*args, forward_fn=self.MLP.forward)[0]
        ELBO = _compute_elbo_smoother(
            self.y_data, self.U_matrices, self.Sig_w, self.Sig_v,
            self.mu_0.detach(), self.Sig_0, self.muhats, self.Sighats_kk,
            self.Sighats_kkp1, forward_fn=self.MLP.forward).to(LL.dtype)
        n_traj, n_t, y_dim = self.y_data.shape
        pen = self._regularization_penalty() / (n_traj * n_t * y_dim)
        self.penalty = pen
        self.LL_reg = LL - pen
        self.ELBO_reg = ELBO - pen
        if not hasattr(self, "reg_history"):
            self.reg_history = []
        self.reg_history.append({"EM_iter": int(getattr(self, "EM_iter", 0)),
                                 "LL": float(LL), "ELBO": float(ELBO), "penalty": float(pen),
                                 "LL_reg": float(LL - pen), "ELBO_reg": float(ELBO - pen)})
        return LL, ELBO, LL - ELBO


    def run_EM_step(self, compute_log_likelihood=False):
        """Run one step of the EM algorithm. First optimize the model parameters, then
        construct optimal latent state estimates and compute the log likelihood objective."""
        print('<------Maximization Step Begins------>')
        reg = getattr(self, "reg", None)
        if reg and reg.get("gamma_G") is None:
            self._freeze_regularization()
        self.V_matrices = _ridge_generator_update(self.u_data, self.muhats, self.Sighats_kk,
                                                  self.Sighats_kkp1, reg["gamma_G"] if reg else 0.0)
        self.U_matrices = _compute_explicit_evolution_matrices(self.u_data, self.V_matrices)
        print('\tOptimizing Explicit Generator Matrices...', end=' ')
        self.Sig_w = _optimize_process_noise_from_A(self.U_matrices, self.muhats, self.Sighats_kk, self.Sighats_kkp1)
        if reg:
            n_trans = self.u_data.shape[0] * self.u_data.shape[1]
            if reg.get("eps_w") is None:
                reg["eps_w"] = reg["ridge_w"] * float(torch.diagonal(self.Sig_w).double().mean())
                reg["gamma_w"] = n_trans * reg["eps_w"]
            W = _W_from_V(self.V_matrices.detach().double())
            eye_z = torch.eye(self.Sig_w.shape[0], dtype=torch.float64, device=self.Sig_w.device)
            add = (reg["gamma_G"] / n_trans) * (W @ W.T).to(self.Sig_w.device) + reg["eps_w"] * eye_z
            self.Sig_w = self.Sig_w + add.to(self.Sig_w.dtype)
            self._apply_cov_floors(("w",))
        print('Decoder Optimization Started....')
        (self.MLP, self.Sig_v, self.nn_loss, self.nn_val_loss) = _optimize_observation_map(
            self.y_data, self.muhats, self.Sighats_kk, self.MLP, self.n_epochs, self.lr_rate,
            self.nn_loss, self.nn_val_loss)
        print('\t\t Finished Decoder Optimization !!!!', end=' ')
        self.H = self.MLP.get_forward_method()
        self.C = self.MLP.compute_jacobian()
        if reg and reg["eps_v"]:
            self.Sig_v = self.Sig_v + reg["eps_v"] * torch.eye(
                self.Sig_v.shape[0], dtype=self.Sig_v.dtype, device=self.Sig_v.device)
        if reg:
            self._apply_cov_floors(("v",))
        print('Optimizing initial condition....')
        (self.mu_0, self.Sig_0) = _optimize_initial_condition(self.muhats, self.Sighats_kk)
        if reg and reg["eps_0"]:
            self.Sig_0 = self.Sig_0 + reg["eps_0"] * torch.eye(
                self.Sig_0.shape[0], dtype=self.Sig_0.dtype, device=self.Sig_0.device)
        if reg:
            self._apply_cov_floors(("0",))
        self.EM_iter = self.EM_iter + 1
        print('<-----------Expectation Step Begins---------->')
        (self.muhats, self.Sighats_kk, self.Sighats_kkp1) = Kalman_Rauch_Step(self.y_data, self.U_matrices, self.C, self.H, self.Sig_w, self.Sig_v, self.mu_0.requires_grad_(), self.Sig_0)
        print('\t Finished Expectation Step !!!')
        if compute_log_likelihood:
            self.LL, self.ELBO, self.KL = self._log_likelihood()

    def predict_yf(self, y_data, u_data, dt: Optional[float] = None, return_cov: bool = False):
        """Filtered observation estimates for a data matrix (e.g. test
        trajectories):

        Parameters
        ----------
        y_data: array or tensor (num_traj, len_traj, num_observations)
            A single trajectory (len_traj, num_observations) is also accepted.
        u_data: array or tensor (num_traj, len_traj-1, num_inputs)
            Inputs with the bias column, as stored in the datasets.
        dt: float, optional
            If given, inputs are multiplied by dt (the model's convention).
            Leave as None if u_data is already scaled.
        return_cov: bool
            Also return observation covariances Sig_v + C Sigma_t C^T.

        Returns
        -------
        y_hat (num_traj, len_traj, num_observations), and y_cov
        (num_traj, len_traj, num_observations, num_observations) if
        return_cov. Numpy arrays if y_data was numpy, otherwise tensors.
        A single input trajectory gives outputs without the leading axis.
        """
        as_numpy = not torch.is_tensor(y_data)
        dev, dtype = self.V_matrices.device, self.V_matrices.dtype
        y = torch.as_tensor(np.asarray(y_data) if as_numpy else y_data, dtype=dtype, device=dev)
        u = torch.as_tensor(u_data if torch.is_tensor(u_data) else np.asarray(u_data), dtype=dtype, device=dev)
        single = y.dim() == 2
        if single:
            y, u = y[None], u[None]
        if y.shape[0] != u.shape[0] or u.shape[1] != y.shape[1] - 1:
            raise ValueError(f"expected u of shape (n, len_traj-1, m) for y {tuple(y.shape)}, got {tuple(u.shape)}")
        if dt is not None:
            u = u * dt
        with torch.no_grad():
            U_matrices = _compute_explicit_evolution_matrices(u.contiguous(), self.V_matrices)
            mu_f, Sig_f = Kalman_Rauch_Step(y.contiguous(), U_matrices, self.C, self.H,
                                            self.Sig_w, self.Sig_v, self.mu_0, self.Sig_0,
                                            filter_only=True)
        out = self.get_y_estimates(mu_f, Sig_f if return_cov else None)
        out = out if return_cov else (out,)
        out = tuple(o.detach()[0] if single else o.detach() for o in out)
        if as_numpy:
            out = tuple(o.cpu().numpy() for o in out)
        return out if return_cov else out[0]

    def get_y_estimates(self, muhats: torch.Tensor, Sighats: Optional[torch.Tensor]=None) -> Union[Tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        """Compute means and covariances of observation variables conditioned on
        the latent state estimates.

        Parameters
        ----------
        muhats: array of shape (num_traj, len_traj, num_states)
            Posterior means of latent states given the observations and current
            model.
        Sighats: array of shape (num_traj, len_traj, num_states, num_states), optional
            Posterior covariances of latent states given the observations and
            current model. If None, only y_means is returned.

        Returns
        -------
        y_means: array of shape (num_traj, len_traj, num_observations)
            Means of the observations conditioned on latent state estimates.
        y_covariances: array of shape (num_traj, len_traj, num_observations,
            num_observations)
            Covariance matrices of the observations conditioned on latent state
            estimates. Only returned if Sighats is provided.
        """
        (num_traj, len_traj, _) = muhats.shape
        device = muhats.device
        y_means = torch.empty((num_traj, len_traj, self.y_dim), dtype=muhats.dtype, device=device)
        if Sighats is not None:
            y_covariances = torch.empty((num_traj, len_traj, self.y_dim, self.y_dim), dtype=muhats.dtype, device=device)
        for traj in range(num_traj):
            for t in range(len_traj):
                if callable(self.H):
                    with torch.enable_grad():
                        x = muhats[traj, t].detach().requires_grad_()
                        y_means[traj, t] = self.H(x).detach()
                        if Sighats is not None:
                            C_x = self.C(x).detach()
                else:
                    y_means[traj, t] = self.h + torch.matmul(self.C, muhats[traj, t])
                    if Sighats is not None:
                        C_x = self.C
                if Sighats is not None:
                    y_covariances[traj, t] = self.Sig_v + torch.matmul(C_x, torch.matmul(Sighats[traj, t], C_x.T))
        if Sighats is not None:
            return (y_means, y_covariances)
        else:
            return y_means

