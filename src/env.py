import numpy as np
from dataclasses import dataclass
from typing import Tuple

@dataclass
class SystemParams:
    N: int
    M: int
    A_max: int
    R: np.ndarray           # shape (N, M), R[u,m]
    p_channel: np.ndarray   # shape (N, M), p_channel[u, c-1] = P(C=c)
    lambdas: np.ndarray     # shape (N,), mean arrival rates

class SingleServerQueueEnv:
    """
    Single server, N users, each slot choose one (u,m).
    Channel state C_u(t) ~ categorical(p_channel[u]) i.i.d. over t.

    We distinguish:
      - 'sample_service' = R[u,m] * 1{C_u >= m}  (what you observe for learning)
      - 'departed' = min(Q[u], sample_service)  (what actually leaves queue)
    """
    def __init__(self, params: SystemParams, rng: np.random.Generator):
        self.p = params
        self.rng = rng
        self.N, self.M = params.N, params.M
        self.S_max = float(np.max(params.R))
        self.reset()

        # Precompute tail probabilities and true means mu[u,m]
        # P(C_u >= m) for m=1..M
        self.tail = np.flip(np.cumsum(np.flip(self.p.p_channel, axis=1), axis=1), axis=1)  # shape (N,M)
        self.mu = self.p.R * self.tail  # shape (N,M)

    def reset(self):
        self.t = 0
        self.Q = np.zeros(self.p.N, dtype=np.float64)
        self.total_arrivals = np.zeros(self.p.N, dtype=np.float64)
        self.total_departures = np.zeros(self.p.N, dtype=np.float64)
        self.queue_area = np.zeros(self.p.N, dtype=np.float64)

    def sample_arrivals(self) -> np.ndarray:
        # Binomial(A_max, p) with mean lambdas => p = lambdas / A_max
        pA = np.clip(self.p.lambdas / max(self.p.A_max, 1), 0.0, 1.0)
        A = self.rng.binomial(self.p.A_max, pA, size=self.p.N).astype(np.float64)
        return A

    def sample_channel_state(self, u: int) -> int:
        # returns c in {1,...,M}
        probs = self.p.p_channel[u]
        c = self.rng.choice(self.p.M, p=probs) + 1
        return int(c)

    def step(self, u: int, m: int) -> Tuple[float, float]:
        """
        Execute one slot with decision (u,m) where u in [0..N-1], m in [1..M].
        Returns (sample_service, departed).
        """
        self.t += 1

        # accumulate queue area for time-average Q
        self.queue_area += self.Q

        # arrivals
        A = self.sample_arrivals()
        self.total_arrivals += A

        # channel + service sample
        c = self.sample_channel_state(u)
        success = 1.0 if c >= m else 0.0
        sample_service = float(self.p.R[u, m-1] * success)

        # actual departures capped by queue
        departed = min(self.Q[u], sample_service)
        self.total_departures[u] += departed

        # queue update
        self.Q += A
        self.Q[u] = max(0.0, self.Q[u] - departed)

        return sample_service, departed
