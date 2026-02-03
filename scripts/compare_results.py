import argparse
import os
import numpy as np
import matplotlib.pyplot as plt

from src.simulate import load_results


def _mean_ci(mat: np.ndarray):
    # mat: (runs, L)
    mean = mat.mean(axis=0)
    if mat.shape[0] >= 2:
        se = mat.std(axis=0, ddof=1) / np.sqrt(mat.shape[0])
    else:
        se = np.zeros_like(mean)
    return mean, 1.96 * se


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paths", nargs="+", required=True,
                    help="List of result jsonl files (one per algorithm).")
    ap.add_argument("--labels", nargs="+", required=True,
                    help="Labels matching --paths order.")
    ap.add_argument("--out", type=str, default="results/compare.png")
    args = ap.parse_args()

    if len(args.paths) != len(args.labels):
        raise ValueError("Number of --paths must match number of --labels.")

    out_dir = os.path.dirname(args.out) or "."
    os.makedirs(out_dir, exist_ok=True)

    # Load all
    dfs = [load_results(p) for p in args.paths]

    # Assume same time grid
    times = np.array(dfs[0].iloc[0]["times"], dtype=int)

    # 1) Compare overall queue learning curve
    plt.figure()
    for df, label in zip(dfs, args.labels):
        Q_mat = np.array(df["avgQ_overall_series"].to_list(), dtype=float)  # (runs, L)
        mean, ci = _mean_ci(Q_mat)
        plt.plot(times, mean, label=label)
        plt.fill_between(times, mean - ci, mean + ci, alpha=0.15)
    plt.xlabel("t")
    plt.ylabel("Running avg queue length (overall)")
    plt.title("Overall queue length vs time (mean ± 95% CI)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(args.out.replace(".png", "_compare_queue.png"), dpi=200, bbox_inches="tight")
    plt.close()

    # 2) Compare regret/t learning curve
    plt.figure()
    for df, label in zip(dfs, args.labels):
        R_mat = np.array(df["avgReg_overall_series"].to_list(), dtype=float)  # (runs, L)
        mean, ci = _mean_ci(R_mat)
        plt.plot(times, mean, label=label)
        plt.fill_between(times, mean - ci, mean + ci, alpha=0.15)
    plt.xlabel("t")
    plt.ylabel("Running Regret/t (overall)")
    plt.title("Regret/t vs time (mean ± 95% CI)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(args.out.replace(".png", "_compare_regret.png"), dpi=200, bbox_inches="tight")
    plt.close()

    # 3) Compare overall delay over time (computed from per-user delay series)
    plt.figure()
    for df, label in zip(dfs, args.labels):
        D_user = np.array(df["avgDelay_u_series"].to_list(), dtype=float)  # (runs, L, N)
        D_overall = D_user.mean(axis=2)  # average over users -> (runs, L)
        mean, ci = _mean_ci(D_overall)
        plt.plot(times, mean, label=label)
        plt.fill_between(times, mean - ci, mean + ci, alpha=0.15)
    plt.xlabel("t")
    plt.ylabel("Running avg delay (overall)")
    plt.title("Overall delay vs time (mean ± 95% CI)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(args.out.replace(".png", "_compare_delay.png"), dpi=200, bbox_inches="tight")
    plt.close()

    # 4) Compare final per-run scalars (boxplots): regret/T, avgQ, avgDelay
    # Regret/T
    plt.figure()
    data = [df["regret_per_T"].to_numpy(dtype=float) for df in dfs]
    #plt.boxplot(data, labels=args.labels, showfliers=True)
    plt.boxplot(data, tick_labels=args.labels, showfliers=True)
    plt.ylabel("Regret / T")
    plt.title("Final Regret/T distribution across runs")
    plt.tight_layout()
    plt.savefig(args.out.replace(".png", "_box_regret.png"), dpi=200, bbox_inches="tight")
    plt.close()

    # AvgQ overall
    plt.figure()
    data = [df["avgQ_overall"].to_numpy(dtype=float) for df in dfs]
    #plt.boxplot(data, labels=args.labels, showfliers=True)
    plt.boxplot(data, tick_labels=args.labels, showfliers=True)
    plt.ylabel("Average queue length (overall)")
    plt.title("Final average queue length distribution across runs")
    plt.tight_layout()
    plt.savefig(args.out.replace(".png", "_box_queue.png"), dpi=200, bbox_inches="tight")
    plt.close()

    # AvgDelay overall
    plt.figure()
    data = [df["avgDelay_overall"].to_numpy(dtype=float) for df in dfs]
    #plt.boxplot(data, labels=args.labels, showfliers=True)
    plt.boxplot(data, tick_labels=args.labels, showfliers=True)
    plt.ylabel("Average delay (overall)")
    plt.title("Final average delay distribution across runs")
    plt.tight_layout()
    plt.savefig(args.out.replace(".png", "_box_delay.png"), dpi=200, bbox_inches="tight")
    plt.close()

    print("Wrote comparison plots with prefix:", args.out.replace(".png", "_compare_*.png"))


if __name__ == "__main__":
    main()
