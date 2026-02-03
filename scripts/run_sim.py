import argparse
from src.config import SimConfig
from src.simulate import run_many

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", type=int, default=20000)
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--Amax", type=int, default=3)
    ap.add_argument("--rho", type=float, default=0.70)
    ap.add_argument("--tag", type=str, default="mwucb")
    ap.add_argument("--algo", type=str, default="mw_ucb",
                    choices=["mw_ucb", "mw_ducb", "mw_epoch_ucb"])

    ap.add_argument("--gamma", type=float, default=0.995)
    ap.add_argument("--epoch_len", type=int, default=1)
    ap.add_argument("--freeze_queue", action="store_true")     # default False; set cfg accordingly
    ap.add_argument("--no_freeze_queue", action="store_true")  # convenience
    ap.add_argument("--delta_mu", type=float, default=0.0)
    ap.add_argument("--log_add", type=int, default=0)
    ap.add_argument("--commit", action="store_true",
                help="Epoch baseline: commit to one action for the full epoch.")
    ap.add_argument("--no_commit", action="store_true",
                help="Epoch baseline: do NOT commit (reschedule each slot).")
    args = ap.parse_args()

    cfg = SimConfig(
        T=args.T,
        num_runs=args.runs,
        seed=args.seed,
        A_max=args.Amax,
        load_rho=args.rho,
        tag=args.tag,
    )
    cfg.algo = args.algo
    cfg.gamma = args.gamma
    cfg.epoch_len = args.epoch_len
    cfg.delta_mu = args.delta_mu
    cfg.log_add = args.log_add

    if args.no_freeze_queue:
        cfg.freeze_queue = False
    elif args.freeze_queue:
        cfg.freeze_queue = True
    # default from config
    cfg.commit = cfg.commit

# override if user specifies
    if args.commit:
        cfg.commit = True
    if args.no_commit:
        cfg.commit = False

    out_path = run_many(cfg)
    print(f"Wrote results to: {out_path}")

if __name__ == "__main__":
    main()
