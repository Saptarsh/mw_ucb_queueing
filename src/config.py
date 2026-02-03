from dataclasses import dataclass
from typing import Optional

@dataclass
class SimConfig:
    # System size
    N: int = 10
    M: int = 5

    # Time horizon and Monte Carlo runs
    T: int = 20000
    num_runs: int = 20
    seed: int = 123

    # Arrivals
    A_max: int = 3
    load_rho: float = 0.70  # scale factor to set lambdas inside capacity

    # UCB parameters
    ucb_c: float = 3.0  # corresponds to sqrt( (c * S_max^2 ln t) / N )

    fixed_system: bool = True
    algo: str = "mw_ucb"          # {"mw_ucb", "mw_ducb", "mw_epoch_ucb"}
    gamma: float = 0.995          # for discounted UCB
    epoch_len: int = 1            # for epoch-based UCB
    freeze_queue: bool = True     # epoch baseline: freeze Q at epoch start
    delta_mu: float = 0.0         # epoch baseline: optional lower bound
    log_add: int = 0              # epoch baseline: if 0, will use N*M inside algo
    commit: bool = False
    # Output
    out_dir: str = "results"
    tag: Optional[str] = None



    

