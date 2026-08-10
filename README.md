# MINGLE Replication

Replication of the **MINGLE** (Manifold-Informed Graph-regularised Low-rank Estimation)
joint factor-graph model for quantitative portfolio construction.

---

## Project Structure

```
project/
├── data/
│   ├── __init__.py
│   └── load_data.py          # Massive API, CSV loader, GBM synthetic panel
├── src/
│   ├── __init__.py
│   ├── mingle/
│   │   ├── __init__.py
│   │   ├── model.py          # ADMM solver: MINGLEConfig, MINGLEState, MINGLEModel
│   │   ├── covariance.py     # sample_covariance, factor_covariance, representation_covariance
│   │   └── adaptive_cutv.py  # Adaptive CutV spectral bisection + portfolio weighting
│   ├── portfolio/
│   │   ├── __init__.py
│   │   ├── strategies.py     # equal_weight, min_variance (MVO), hrp, metrics
│   │   └── backtest.py       # PortfolioBacktester, BacktestResult
│   └── utils/
│       ├── __init__.py
│       └── math_utils.py     # Matrix utilities: decay matrix, SVD, Stiefel, RBF, etc.
├── exp/                      # Experiment scripts (exp_1 … exp_5)
├── results/
│   └── RESULTS.md            # Experiment results summary
├── tests/
│   ├── __init__.py
│   ├── test_math_utils.py
│   ├── test_mingle_model.py
│   ├── test_adaptive_cutv.py
│   ├── test_portfolio_strategies.py
│   ├── test_covariance.py
│   └── test_data_loading.py
├── AGENTS.md                 # Agent memory / repository knowledge base
├── requirements.txt
└── README.md
```

---

## Installation

```bash
pip install -r requirements.txt
```

Python ≥ 3.10 is required.

---

## Usage

### Synthetic data

```python
import sys; sys.path.insert(0, '/workspace/project')
from data.load_data import get_synthetic_panel, compute_log_returns

panel = get_synthetic_panel(n_assets=50, n_days=504, seed=42)  # (504, 50)
log_ret = compute_log_returns(panel)                            # (503, 50)
```

### Running MINGLE

```python
from src.utils.math_utils import exponential_decay_matrix
from src.mingle.model import MINGLEModel, MINGLEConfig

X = log_ret.values.T          # (50, 503) — assets × time
Omega = exponential_decay_matrix(X.shape[1])

state = MINGLEModel(MINGLEConfig(k=6, max_iter=200)).fit(X, Omega)
print(state.converged, state.n_iter)
```

### Covariance estimation

```python
from src.mingle.covariance import representation_covariance

Sigma_R, Sigma_F, Psi = representation_covariance(state.B, state.F, X, Omega)
```

### Adaptive CutV clustering

```python
from src.mingle.adaptive_cutv import adaptive_cutv, contagion_cut_weights

leaves, _ = adaptive_cutv(Sigma_R, C=24)
weights = contagion_cut_weights(leaves, state.W, X.shape[0])
```

### Portfolio strategies

```python
from src.portfolio.strategies import equal_weight, min_variance, hrp, compute_performance_metrics

w_ew  = equal_weight(50)
w_mv  = min_variance(Sigma_R)
w_hrp = hrp(log_ret.values)
```

### Backtesting

```python
from src.portfolio.backtest import PortfolioBacktester
from src.portfolio.strategies import min_variance

bt = PortfolioBacktester(panel, rebalance_dates=panel.index[::63].tolist(), tc_bps_list=[0, 10, 50])
results = bt.run(lambda Sigma, ret: min_variance(Sigma), strategy_name='MinVar')
print(results[0.0].metrics)
```

---

## Key Parameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| k | 6 | Number of latent factors |
| λ | 0.1 | Graph Laplacian regularisation |
| α | 2.2 | L1 sparsity on graph variable V |
| β | 3.0 | Log-barrier weight for degree d |
| δ | 1.0 | Off-diagonal F-covariance penalty |
| ω | 0.997 | Exponential decay factor |
| ρ_B, ρ_W, ρ_d | 1.0 | ADMM augmented Lagrangian penalties |
| C | 24 | Number of CutV leaf clusters |
| ε | 1e-6 | Log-barrier numerical floor |

---

## Running Tests

```bash
cd /workspace/project
pytest tests/ -v
```

All tests use real code paths (no mocks).

---

## Experiments

Experiment scripts in `exp/` reproduce the paper's five main experiments:

| Script | Description |
|--------|-------------|
| exp_1  | In-sample factor reconstruction quality |
| exp_2  | Out-of-sample covariance forecasting |
| exp_3  | Portfolio performance vs. baselines |
| exp_4  | CutV cluster stability analysis |
| exp_5  | VIX regime-conditional performance |

Results are saved to `results/`. See `results/RESULTS.md` for a summary.

---

## Results

See [`results/RESULTS.md`](results/RESULTS.md) for a summary of experiment outputs and
comparison tables against baseline methods (EW, sample-cov MVO, standard HRP).
