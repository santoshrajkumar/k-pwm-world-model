import numpy as np
from scipy.special import eval_legendre

class KPWM_latent_init:
    def __init__(self, Y_data, U_data, q, dt):
        """Y_data: (n_traj, n_t, y_dim) U_data: (n_traj, n_t-1, u_dim) can include constant
        control column q: delay length in samples dt: sampling time"""
        self.Y_data = np.asarray(Y_data)
        self.U_data = np.asarray(U_data)
        self.q = q
        self.dt = dt

        self.n_traj, self.n_t, self.y_dim = self.Y_data.shape
        self.u_dim = self.U_data.shape[2]

        if self.n_traj <= 10:
            raise ValueError("Number of trajectories must be > 10.")

        if self.U_data.shape[0] != self.n_traj:
            raise ValueError("Y_data and U_data must have same number of trajectories.")

        if self.U_data.shape[1] != self.n_t - 1:
            raise ValueError("U_data must have shape (n_traj, n_t-1, u_dim).")

        if self.q >= self.n_t:
            raise ValueError("q must be smaller than n_t.")

        self.H = None
        self.H_plus = None
        self.U_hankel = None

        self.U_r = None
        self.S = None
        self.r = None
        self.energy = None

        self.phi = None
        self.phi_plus = None

        self.phi_min = None
        self.phi_max = None

        self.Z = None
        self.Z_plus = None

        self.V_list = None
        self.traj_ids = None

        self.Sigma_w = None
        self.mu_0 = None
        self.Sigma_0 = None

    def init_gen(
        self,
        n_selected=10,
        energy_threshold=0.99,
        degree=3,
        ridge=1e-6,
        seed=0,
        verbose=True,
    ):
        """Koopman-consistent initialization: Hankel SVD (energy_threshold sets the rank r),
        Legendre lift of degree `degree` (N = degree * r) and ridge-regressed generators.
        Returns the generator matrices V_list."""

        if n_selected > self.n_traj:
            raise ValueError("n_selected cannot exceed number of trajectories.")

        rng = np.random.default_rng(seed)
        self.traj_ids = rng.choice(self.n_traj, size=n_selected, replace=False)

        self.energy_threshold = energy_threshold
        self.degree = degree
        self.ridge = ridge

        self._build_multi_traj_hankel()
        self._fit_svd()
        self._legendre_lift()
        self._learn_generator()
        self._compute_noise_statistics()

        if verbose:
            self.summary()

        return self.V_list

    def _build_hankel_pair(self, Y_traj):
        n_cols = self.n_t - self.q

        H = np.stack(
            [Y_traj[k:k+self.q].reshape(-1) for k in range(n_cols)],
            axis=1
        )

        H_plus = np.stack(
            [Y_traj[k+1:k+self.q+1].reshape(-1) for k in range(n_cols)],
            axis=1
        )

        return H, H_plus

    def _build_multi_traj_hankel(self):
        H_blocks = []
        H_plus_blocks = []
        U_blocks = []

        for traj_id in self.traj_ids:
            Y_traj = self.Y_data[traj_id]
            U_traj = self.U_data[traj_id]

            H, H_plus = self._build_hankel_pair(Y_traj)

            U_aligned = U_traj[self.q-1:self.q-1 + H.shape[1]]

            H_blocks.append(H)
            H_plus_blocks.append(H_plus)
            U_blocks.append(U_aligned)

        self.H = np.hstack(H_blocks)
        self.H_plus = np.hstack(H_plus_blocks)
        self.U_hankel = np.vstack(U_blocks)

    def _fit_svd(self):
        U, S, _ = np.linalg.svd(self.H, full_matrices=False)

        energy = np.cumsum(S**2) / np.sum(S**2)
        r = np.searchsorted(energy, self.energy_threshold) + 1

        self.U_r = U[:, :r]
        self.S = S
        self.r = r
        self.energy = energy

        self.phi = (self.U_r.T @ self.H).T
        self.phi_plus = (self.U_r.T @ self.H_plus).T

    def _scale_to_minus_one_one(self, X, xmin=None, xmax=None, eps=1e-8):
        if xmin is None:
            xmin = X.min(axis=0)
        if xmax is None:
            xmax = X.max(axis=0)

        Xs = 2.0 * (X - xmin) / (xmax - xmin + eps) - 1.0
        Xs = np.clip(Xs, -1.0, 1.0)

        return Xs, xmin, xmax

    def _legendre_lift(self):
        phi_scaled, self.phi_min, self.phi_max = self._scale_to_minus_one_one(
            self.phi
        )

        phi_plus_scaled, _, _ = self._scale_to_minus_one_one(
            self.phi_plus,
            xmin=self.phi_min,
            xmax=self.phi_max
        )

        self.Z = self._legendre_features(phi_scaled)
        self.Z_plus = self._legendre_features(phi_plus_scaled)

    def _legendre_features(self, phi):
        N, r = phi.shape
        features = [np.ones((N, 1))]

        for j in range(r):
            for d in range(1, self.degree + 1):
                features.append(eval_legendre(d, phi[:, j]).reshape(N, 1))

        return np.hstack(features)

    def _learn_generator(self):
        """Ridge regression of the generators: z_{k+1} = (I + dt sum_i u_i V_i)^T z_k, V_i[:, 0] = 0."""

        Z = self.Z
        Z_plus = self.Z_plus
        U = self.U_hankel

        N, z_dim = Z.shape

        Zdot_nonconst = (Z_plus[:, 1:] - Z[:, 1:]) / self.dt

        Phi = np.hstack([
            U[:, i:i+1] * Z
            for i in range(self.u_dim)
        ])

        A = Phi.T @ Phi + self.ridge * np.eye(Phi.shape[1])
        W = np.linalg.solve(A, Phi.T @ Zdot_nonconst)

        self.V_list = []

        for i in range(self.u_dim):
            block = W[i*z_dim:(i+1)*z_dim, :]

            V_i = np.zeros((z_dim, z_dim))
            V_i[:, 1:] = block
            V_i[:, 0] = 0.0

            self.V_list.append(V_i)

    def _compute_noise_statistics(self):
        Z = self.Z
        Z_plus = self.Z_plus
        U = self.U_hankel

        Z_plus_pred = Z.copy()
        for i in range(self.u_dim):
            Z_plus_pred += self.dt * (U[:, i:i+1] * (Z @ self.V_list[i]))

        W_noise = Z_plus - Z_plus_pred
        self.Sigma_w = np.cov(W_noise[:, 1:], rowvar=False)

        n_cols = self.n_t - self.q
        Z_init_list = []
        for i in range(len(self.traj_ids)):
            idx = i * n_cols
            Z_init_list.append(Z[idx])
        Z_init = np.array(Z_init_list)

        self.mu_0 = np.mean(Z_init[:, 1:], axis=0)
        self.Sigma_0 = np.cov(Z_init[:, 1:], rowvar=False)






















