import argparse
import os
from src.simulate import load_results
from src.plotting import plot_summary, plot_learning_curves, plot_per_user_curves

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", type=str, required=True)
    ap.add_argument("--out", type=str, default="results/plots.png")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    df = load_results(args.path)

    # Print a quick scalar summary
    print("Runs:", len(df))
    print("Mean Regret/T:", df["regret_per_T"].mean())
    print("Mean avgQ:", df["avgQ_overall"].mean())
    print("Mean avgDelay:", df["avgDelay_overall"].mean())

    plot_summary(df, save_path=args.out)
    plot_learning_curves(df, save_path=args.out)
    plot_per_user_curves(df, save_path=args.out)

    print(f"Saved plots under prefix: {args.out.replace('.png','_*.png')}")
    

if __name__ == "__main__":
    main()
