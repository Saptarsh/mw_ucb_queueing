import os
import json
import numpy as np
import pandas as pd
from typing import Dict, Any, Optional

from .config import SimConfig
from .env import SystemParams, SingleServerQueueEnv
from .algorithm import MaxWeightUCB, MaxWeightDiscountedUCB, MaxWeightEpochUCB

def make_system_params(cfg: SimConfig, rng: np.random.Generator) -> SystemParams:
    N, M = cfg.N, cfg.M

    # Rates R[u,m] = m+1
    R = np.tile(np.arange(1, M+1, dtype=np.float64), (N, 1))

    # Channel distributions: heterogeneous via Dirichlet
    # Feel free to tune concentration for more/less diversity.
    alpha = np.linspace(1.0, 3.0, M)  # mild preference towards higher states
    p_channel = np.zeros((N, M), dtype=np.float64)
    for u in range(N):
        # user-specific perturbation
        a_u = alpha + 0.3 * rng.random(M)
        p_channel[u] = rng.dirichlet(a_u)

    # Compute mu for best-rate-based lambda construction
    tail = np.flip(np.cumsum(np.flip(p_channel, axis=1), axis=1), axis=1)   # P(C>=m)
    mu = R * tail  # mean service if always transmitting regardless of Q

    # Choose time fractions and lambdas inside capacity
    f = np.ones(N, dtype=np.float64) / N
    best_mu = mu.max(axis=1)
    lambdas = cfg.load_rho * f * best_mu

    # Ensure bounded arrivals via Binomial(A_max, pA), with mean lambdas = A_max pA
    # So we need lambdas <= A_max. If not, increase A_max or reduce load_rho.
    if np.any(lambdas > cfg.A_max):
        raise ValueError(
            f"Some lambdas exceed A_max={cfg.A_max}. "
            "Increase A_max or reduce load_rho."
        )

    return SystemParams(N=N, M=M, A_max=cfg.A_max, R=R, p_channel=p_channel, lambdas=lambdas)

from typing import Optional  # add near top

def run_one(cfg: SimConfig, seed: int, params: Optional[SystemParams] = None) -> Dict[str, Any]:

    rng = np.random.default_rng(seed)
    if params is None:
        params = make_system_params(cfg, rng)
    R = params.R
    lambdas = params.lambdas

    env = SingleServerQueueEnv(params, rng)
    #algo = MaxWeightUCB(cfg.N, cfg.M, env.S_max, cfg.ucb_c, rng)
    R = params.R

    if cfg.algo == "mw_ucb":
        algo = MaxWeightUCB(cfg.N, cfg.M, env.S_max, cfg.ucb_c, rng)

    elif cfg.algo == "mw_ducb":
        algo = MaxWeightDiscountedUCB(cfg.N, cfg.M, R, cfg.ucb_c, cfg.gamma, rng)

    elif cfg.algo == "mw_epoch_ucb":
        algo = MaxWeightEpochUCB(
            cfg.N, cfg.M, R,
            epoch_len=cfg.epoch_len,
            rng=rng,
            ucb_c=cfg.ucb_c,
            freeze_queue=cfg.freeze_queue,
            commit=getattr(cfg, "commit", False),
            log_add=cfg.log_add,
            )

    # For regret: oracle uses true mu
    mu_true = env.mu  # shape (N,M)

    regret = 0.0

    # Store time series (optional; can be large if T is large)
    # Here we store running averages for plotting smooth curves.
    log_every = max(1, cfg.T // 1000)  # about 1000 points
    times = []
    avgQ_overall = []
    avgReg_overall = []
    avgQ_u_series = []
    avgDelay_u_series = []


    for t in range(1, cfg.T + 1):
        Q = env.Q

        # choose action
        u, m = algo.select(Q, t)

        # compute instantaneous pseudo-regret using current Q and true mu
        oracle_val = float(np.max(Q.reshape(-1,1) * mu_true))
        chosen_val = float(Q[u] * mu_true[u, m-1])
        regret += (oracle_val - chosen_val)

        # step
        sample_service, _ = env.step(u, m)

        # update algorithm using observed sample_service
        algo.update(u, m, sample_service)

        if t % log_every == 0:
            times.append(t)
            # time-average queue length up to now
            avgQ = env.queue_area / float(t)
            avgQ_overall.append(float(np.mean(avgQ)))
            avgReg_overall.append(regret / float(t))
            avgQ_u = env.queue_area / float(t)          # shape (N,)
            avgQ_u_series.append(avgQ_u.tolist())

            avgDelay_u = avgQ_u / np.maximum(lambdas, 1e-12)
            avgDelay_u_series.append(avgDelay_u.tolist())


    # Final averages
    avgQ_u = env.queue_area / float(cfg.T)  # per-user avg queue
    #lambdas = params.lambdas

    # Little's law delay estimate (avoid divide-by-zero)
    avgDelay_u = avgQ_u / np.maximum(lambdas, 1e-12)

    out = {
        "cfg": cfg.__dict__,
        "seed": seed,
        "lambdas": lambdas.tolist(),
        "p_channel": params.p_channel.tolist(),
        "mu_true": mu_true.tolist(),
        "avgQ_u": avgQ_u.tolist(),
        "avgQ_overall": float(np.mean(avgQ_u)),
        "avgDelay_u": avgDelay_u.tolist(),
        "avgDelay_overall": float(np.mean(avgDelay_u)),
        "regret_total": float(regret),
        "regret_per_T": float(regret / float(cfg.T)),
        "times": times,
        "avgQ_overall_series": avgQ_overall,
        "avgReg_overall_series": avgReg_overall,
        "avgQ_u_series": avgQ_u_series,
        "avgDelay_u_series": avgDelay_u_series,

    }
    return out

def run_many(cfg: SimConfig) -> str:
    os.makedirs(cfg.out_dir, exist_ok=True)

    tag = cfg.tag if cfg.tag is not None else "mwucb"
    out_path = os.path.join(cfg.out_dir, f"{tag}_N{cfg.N}_M{cfg.M}_T{cfg.T}_R{cfg.num_runs}.jsonl")

    base_params = None
    if cfg.fixed_system:
        rng_params = np.random.default_rng(cfg.seed)
        base_params = make_system_params(cfg, rng_params)

    with open(out_path, "w") as f:
        for r in range(cfg.num_runs):
            seed_r = cfg.seed + 1000 * r
            res = run_one(cfg, seed_r, params=base_params)
            f.write(json.dumps(res) + "\n")

    return out_path


def load_results(path: str) -> pd.DataFrame:
    records = []
    with open(path, "r") as f:
        for line in f:
            records.append(json.loads(line))
    return pd.DataFrame(records)
