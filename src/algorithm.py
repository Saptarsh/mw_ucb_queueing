import numpy as np
from typing import Tuple, Optional

class MaxWeightUCB:
    """
    Maintains UCB estimates for each (u,m) arm.
    Chooses argmax_u,m Q[u] * tilde_mu[u,m].
    """
    def __init__(self, N: int, M: int, S_max: float, ucb_c: float, rng: np.random.Generator):
        self.N, self.M = N, M
        self.S_max = float(S_max)
        self.ucb_c = float(ucb_c)
        self.rng = rng

        self.counts = np.zeros((N, M), dtype=np.int64)
        self.means = np.zeros((N, M), dtype=np.float64)

        # Optional forced exploration to avoid 0*inf and ensure all arms sampled
        self._init_order = [(u, m) for u in range(N) for m in range(1, M+1)]
        self._init_idx = 0

    def select(self, Q: np.ndarray, t: int) -> tuple[int, int]:
        # Forced exploration until every arm has at least 1 sample
        if self._init_idx < len(self._init_order):
            u, m = self._init_order[self._init_idx]
            self._init_idx += 1
            return u, m

        ln_t = np.log(max(t, 2))

        # UCB bonus; for counts=0 (shouldn't happen after init), set very large
        bonus = np.zeros((self.N, self.M), dtype=np.float64)
        mask = self.counts > 0
        bonus[mask] = np.sqrt((self.ucb_c * (self.S_max ** 2) * ln_t) / self.counts[mask])
        bonus[~mask] = 1e9

        tilde_mu = np.minimum(self.S_max, self.means + bonus)  # optimistic mean

        # score[u,m] = Q[u]*tilde_mu[u,m]
        scores = tilde_mu * Q.reshape(-1, 1)

        # break ties randomly for robustness
        best = np.argwhere(scores == np.max(scores))
        idx = self.rng.integers(len(best))
        u_star, m0 = best[idx]
        return int(u_star), int(m0 + 1)

    def update(self, u: int, m: int, sample_service: float):
        j = m - 1
        self.counts[u, j] += 1
        n = self.counts[u, j]
        old = self.means[u, j]
        self.means[u, j] = old + (sample_service - old) / float(n)




class MaxWeightDiscountedUCB:
    def __init__(self, N, M, R, ucb_c, gamma, rng):
        assert 0.0 < gamma <= 1.0
        self.N, self.M = N, M
        self.R = np.asarray(R, dtype=np.float64)          # (N, M)
        self.ucb_c = float(ucb_c)
        self.gamma = float(gamma)
        self.rng = rng

        self.n_tilde = np.zeros((N, M), dtype=np.float64)
        self.s_tilde = np.zeros((N, M), dtype=np.float64)
        self.R_max = float(np.max(R))
        self.S_max = float(np.max(R))

        # forced exploration (critical)
        self._init_order = [(u, m) for u in range(N) for m in range(1, M + 1)]
        self._init_idx = 0

    #def _discount_all(self):
    #    if self.gamma < 1.0:
    #        self.n_tilde *= self.gamma
    #        self.s_tilde *= self.gamma

    def _log_sum_gamma(self, t: int) -> float:
        if t <= 1:
            return 0.0
        if self.gamma >= 1.0:
            return float(np.log(t))
        s = (1.0 - (self.gamma ** t)) / (1.0 - self.gamma)
        return float(np.log(max(s, 1.0)))

    def select(self, Q, t):
        Q = np.asarray(Q, dtype=np.float64).reshape(self.N)

        # forced exploration
        if self._init_idx < len(self._init_order):
            u, m = self._init_order[self._init_idx]
            self._init_idx += 1
            return u, m

        denom = np.maximum(self.n_tilde, 1e-12)
        mu_hat = self.s_tilde / denom

        log_term = self._log_sum_gamma(t)
        # Hoeffding scaling with per-arm range R[u,m]
        b =  self.S_max * np.sqrt((self.ucb_c * np.maximum(log_term, 0.0)) / denom)

        mu_ucb = np.minimum(self.S_max, mu_hat + b)

        scores = Q[:, None] * mu_ucb
        best = np.argwhere(scores == np.max(scores))
        u, j = best[self.rng.integers(len(best))]
        return int(u), int(j + 1)

    def update(self, u, m, observed_service):
        # Only discount the arm we touch; others already have their
        # discounted mass from prior steps and should not be reset.
        j = m - 1
        self.n_tilde[u, j] = self.gamma * self.n_tilde[u, j] + 1.0
        self.s_tilde[u, j] = self.gamma * self.s_tilde[u, j] + float(observed_service)


class MaxWeightEpochUCB:
    def __init__(self, N, M, R, epoch_len, rng,
                 ucb_c, freeze_queue=True, commit=False, log_add=0):
        self.N, self.M = N, M
        self.R = np.asarray(R, dtype=np.float64)
        self.S_max = float(np.max(R))
        self.ucb_c = float(ucb_c)
        self.epoch_len = int(epoch_len)
        self.rng = rng
        self.freeze_queue = bool(freeze_queue)
        self.commit = bool(commit)
        self.log_add = int(log_add) 

        self.n = np.zeros((N, M), dtype=np.float64)
        self.s = np.zeros((N, M), dtype=np.float64)

        self.epoch_end = 0
        self.Q_freeze = np.zeros(N, dtype=np.float64)
        self.mu_ucb_epoch = np.zeros((N, M), dtype=np.float64)
        self.action_epoch = (0, 1)

        # forced exploration
        self._init_order = [(u, m) for u in range(N) for m in range(1, M + 1)]
        self._init_idx = 0

    def _recompute_ucb(self, t0: int):
        denom = np.maximum(self.n, 1e-12)
        mu_hat = self.s / denom
        log_term = float(np.log(max(t0, 2)))  # no log_add shift
        rad = self.S_max * np.sqrt((self.ucb_c * log_term) / denom)
        mu_ucb = np.minimum(self.S_max, mu_hat + rad)
        mu_ucb = np.where(self.n > 0.0, mu_ucb, self.S_max)
        self.mu_ucb_epoch = mu_ucb


    def _pick_action(self, Q_use: np.ndarray):
        scores = Q_use[:, None] * self.mu_ucb_epoch
        best = np.argwhere(scores == np.max(scores))
        u, j = best[self.rng.integers(len(best))]
        return int(u), int(j + 1)


    def select(self, Q, t):
        Q = np.asarray(Q, dtype=np.float64).reshape(self.N)

        if self._init_idx < len(self._init_order):
            u, m = self._init_order[self._init_idx]
            self._init_idx += 1
            return u, m

        if t == 1 or t > self.epoch_end:
            if self.freeze_queue and self.commit:
                self.Q_freeze = Q.copy()
            self._recompute_ucb(t0=t)
            self.epoch_end = t + self.epoch_len - 1
            if self.commit:
                Q_use = self.Q_freeze if self.freeze_queue else Q
                self.action_epoch = self._pick_action(Q_use)

        if self.commit:
            return self.action_epoch

        # non-commit: always use live queue
        Q_use = Q
        return self._pick_action(Q_use)

    def update(self, u, m, observed_service):
        j = m - 1
        self.n[u, j] += 1.0
        self.s[u, j] += float(observed_service)
