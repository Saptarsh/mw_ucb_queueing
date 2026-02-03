import os
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from typing import Optional

def plot_summary(df: pd.DataFrame, save_path: Optional[str] = None):
    # Average per-run scalars
    regret_per_T = df["regret_per_T"].to_numpy()
    avgQ = df["avgQ_overall"].to_numpy()
    avgDelay = df["avgDelay_overall"].to_numpy()

    fig1 = plt.figure()
    plt.hist(regret_per_T, bins=15)
    plt.xlabel("Regret / T")
    plt.ylabel("Count")
    plt.title("Distribution over runs: Regret/T")
    if save_path:
        fig1.savefig(save_path.replace(".png", "_hist_regret.png"), bbox_inches="tight")

    fig2 = plt.figure()
    plt.hist(avgQ, bins=15)
    plt.xlabel("Average queue length (overall)")
    plt.ylabel("Count")
    plt.title("Distribution over runs: Average queue length")
    if save_path:
        fig2.savefig(save_path.replace(".png", "_hist_queue.png"), bbox_inches="tight")

    fig3 = plt.figure()
    plt.hist(avgDelay, bins=15)
    plt.xlabel("Average delay (overall, Little's law)")
    plt.ylabel("Count")
    plt.title("Distribution over runs: Average delay")
    if save_path:
        fig3.savefig(save_path.replace(".png", "_hist_delay.png"), bbox_inches="tight")

def plot_learning_curves(df: pd.DataFrame, save_path: Optional[str] = None):
    # Align series by time index (they should be same lengths if cfg fixed)
    times = df.iloc[0]["times"]
    T = np.array(times, dtype=np.int64)

    Q_mat = np.stack(df["avgQ_overall_series"].to_list(), axis=0)  # (runs, L)
    R_mat = np.stack(df["avgReg_overall_series"].to_list(), axis=0)

    Q_mean = Q_mat.mean(axis=0)
    Q_se = Q_mat.std(axis=0, ddof=1) / np.sqrt(Q_mat.shape[0])

    R_mean = R_mat.mean(axis=0)
    R_se = R_mat.std(axis=0, ddof=1) / np.sqrt(R_mat.shape[0])

    fig1 = plt.figure()
    plt.plot(T, Q_mean)
    plt.fill_between(T, Q_mean - 1.96 * Q_se, Q_mean + 1.96 * Q_se, alpha=0.2)
    plt.xlabel("t")
    plt.ylabel("Running avg queue length (overall)")
    plt.title("Queue length learning curve (mean ± 95% CI)")
    if save_path:
        fig1.savefig(save_path.replace(".png", "_curve_queue.png"), bbox_inches="tight")

    fig2 = plt.figure()
    plt.plot(T, R_mean)
    plt.fill_between(T, R_mean - 1.96 * R_se, R_mean + 1.96 * R_se, alpha=0.2)
    plt.xlabel("t")
    plt.ylabel("Running Regret/t (overall)")
    plt.title("Regret/t learning curve (mean ± 95% CI)")
    if save_path:
        fig2.savefig(save_path.replace(".png", "_curve_regret.png"), bbox_inches="tight")

def plot_per_user_curves(df: pd.DataFrame, save_path: Optional[str] = None):
    """
    Plots per-user running averages over time, averaged across runs:
      - queue length per user
      - delay per user (Little's law), both as functions of time

    Expects df to contain:
      - "times": list[int]
      - "avgQ_u_series": list over runs of shape (L, N)
      - "avgDelay_u_series": list over runs of shape (L, N)
    """
    required = ["times", "avgQ_u_series", "avgDelay_u_series"]
    for col in required:
        if col not in df.columns:
            raise ValueError(
                f"Missing column '{col}' in results. "
                "Make sure you logged per-user series in simulate.py."
            )

    times = np.array(df.iloc[0]["times"], dtype=np.int64)

    # (runs, L, N)
    Q_series = np.array(df["avgQ_u_series"].to_list(), dtype=np.float64)
    D_series = np.array(df["avgDelay_u_series"].to_list(), dtype=np.float64)

    # sanity checks
    if Q_series.ndim != 3 or D_series.ndim != 3:
        raise ValueError(
            f"Expected 3D arrays (runs, L, N). Got shapes: "
            f"Q_series={Q_series.shape}, D_series={D_series.shape}"
        )

    Q_mean = Q_series.mean(axis=0)  # (L, N)
    Q_se = Q_series.std(axis=0, ddof=1) / np.sqrt(Q_series.shape[0])

    D_mean = D_series.mean(axis=0)  # (L, N)
    D_se = D_series.std(axis=0, ddof=1) / np.sqrt(D_series.shape[0])

    # --- Per-user queue ---
    fig1 = plt.figure()
    for u in range(Q_mean.shape[1]):
        plt.plot(times, Q_mean[:, u], label=f"User {u+1}")
    plt.xlabel("t")
    plt.ylabel("Running avg queue length")
    plt.title("Per-user queue length (mean over runs)")
    plt.legend(ncol=2, fontsize=8)
    plt.tight_layout()

    # --- Per-user delay ---
    fig2 = plt.figure()
    for u in range(D_mean.shape[1]):
        plt.plot(times, D_mean[:, u], label=f"User {u+1}")
    plt.xlabel("t")
    plt.ylabel("Running avg delay (Little's law)")
    plt.title("Per-user delay (mean over runs)")
    plt.legend(ncol=2, fontsize=8)
    plt.tight_layout()

    if save_path:
        out_dir = os.path.dirname(save_path) or "."
        os.makedirs(out_dir, exist_ok=True)

        fig1.savefig(save_path.replace(".png", "_curve_queue_per_user.png"),
                     bbox_inches="tight", dpi=200)
        fig2.savefig(save_path.replace(".png", "_curve_delay_per_user.png"),
                     bbox_inches="tight", dpi=200)

    plt.close(fig1)
    plt.close(fig2)

