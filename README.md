# Max-Weight UCB Queueing Sim

Monte‑Carlo simulator that compares max‑weight style UCB algorithms on a single‑server multi‑user queueing system.

## Getting Started
- Python: 3.10+ recommended
- Install deps: `pip install -r requirements.txt`
- Optional: activate the existing `.venv` with `source .venv/bin/activate`

## Run a Simulation
```bash
python scripts/run_sim.py --T 20000 --runs 20 --seed 123 --rho 0.7 --algo mw_ucb --tag demo
```
Outputs JSONL to `results/` (ignored by git). See `scripts/plot_results.py` for quick visualization.

## Repo Layout
- `src/config.py` – experiment parameters dataclass
- `src/simulate.py` – simulation + result logging
- `src/algorithm.py` – max‑weight UCB variants
- `scripts/` – CLIs to run and plot experiments
- `requirements.txt` – minimal dependencies

## Git Quickstart
```bash
git init
git add .
git commit -m "Initial commit"
```
