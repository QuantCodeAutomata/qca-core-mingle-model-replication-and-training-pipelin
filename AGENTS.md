# MINGLE Repository Agent Memory

## Repository Purpose
Replication of MINGLE joint factor-graph representation model for quantitative finance.

## Key Architecture
- src/mingle/model.py: Core ADMM solver (custom - no library equivalent)
- src/mingle/covariance.py: Sigma_S, Sigma_B, Sigma_R estimators
- src/mingle/adaptive_cutv.py: Adaptive CutV spectral bisection (custom)
- src/portfolio/strategies.py: EW, MVO, HRP allocation utilities
- data/load_data.py: Massive API + synthetic data fallback
- exp/: Experiment scripts exp_1 through exp_5

## Key Parameters
k=6, lambda=0.1, alpha=2.2, beta=3.0, delta=1.0, omega=0.997, rho_B=rho_W=rho_d=1.0, C=24 (CutV clusters), epsilon=1e-6

## Implementation Assumptions
- Omega[t,t]=omega^(T-1-t), most recent t=T-1 has weight 1.0
- ADMM penalties rho=1.0 (not specified in paper)
- Max ADMM iters: 200, tolerance 1e-4
- F gradient step 0.01, B gradient step 0.1
- VIX regimes: Calm<15, 15<=Elevated<25, Crisis>=25
- No-LR ablation: k=1 (paper's exact formulation unspecified)
- Synthetic sectors: cyclic assignment when GICS unavailable
- TC turnover convention: sum(|w_new-w_old|)/2

## Libraries
- PyPortfolioOpt: MVO/min-variance
- skfolio: HRP
- scipy: SVD, eigh, linear solves
- networkx: graph inspection
- sklearn: pairwise distances for RBF

---

# MINGLE Project — Agent Memory (Detailed)

## Project Layout

```
project/
├── data/
│   ├── __init__.py            # empty
│   └── load_data.py           # price-panel helpers (Massive API / CSV / GBM)
├── src/
│   ├── __init__.py            # empty
│   ├── mingle/
│   │   ├── __init__.py        # empty
│   │   ├── model.py           # MINGLE ADMM solver (MINGLEConfig, MINGLEState, MINGLEModel)
│   │   ├── covariance.py      # sample_covariance, factor_covariance, representation_covariance
│   │   └── adaptive_cutv.py   # CutV hierarchical spectral clustering + weighting
│   └── utils/
│       ├── __init__.py        # empty
│       └── math_utils.py      # exponential_decay_matrix, weighted_svd, stiefel_projection,
│                              #   rbf_graph_init, soft_threshold, sym_proj, ensure_psd,
│                              #   condition_number_2norm
├── exp/                       # experiment scripts (empty)
├── results/
│   └── RESULTS.md
└── tests/                     # test directory (empty)
```

All code uses Python ≥ 3.10, numpy 1.26, scipy 1.14, pandas 2.2.
Run from `/workspace/project` with `sys.path.insert(0, '.')`.

## Key Design Decisions

### MINGLE ADMM (src/mingle/model.py)

The ADMM variable split is: B = Q (Stiefel), W = V (sparse non-neg), W@1 = d (log-barrier).

**W-update — exact Sherman-Morrison solve (not the spec's decoupled approximation)**

The spec's formula `W_raw = (rho_W*v_hat + rho_d*(outer(q,1)+outer(1,q))/2 - lambda*D_B) / (rho_W+rho_d)` diverges because the row-sum variable `d` grows unboundedly in a feedback loop with W.

The correct formula solves the KKT system per row i via Sherman-Morrison:

```
RHS[i,j] = rho_W * v_hat[i,j] + rho_d * q[i] - lambda * D_B[i,j]
s[i]      = sum_j RHS[i,j]
W_row[i,j] = RHS[i,j]/rho_W - rho_d * s[i] / (rho_W * (rho_W + n * rho_d))
W           = (W_row + W_row.T) / 2   # symmetrize
```

This is numerically stable: when `d ≈ W@1` (constraint satisfied), the correction term cancels and W stays approximately constant.

**B-update — gradient step with Lipschitz step size**

`step_B = 1 / (2 * ||F@Ω@F^T||_2 + 2 * λ * ||L||_2 + ρ_B)`

**F-update — fixed gradient step** with `step_size_F = 0.01` (from config), clipped to ±1e³.

**d-update — closed-form quadratic root**

For each asset i: solve `ρ_d d² + ρ_d(ε−c)d − ρ_d cε − β = 0` for the positive root.

### Data API (data/load_data.py)

The Massive REST client returns aggregates with `.timestamp` (Unix ms) and `.close`.
`fetch_price_panel` normalises timestamps to UTC dates and forward-fills.
`get_synthetic_panel` uses a k=5 factor GBM for reproducible synthetic data.

### Adaptive CutV (src/mingle/adaptive_cutv.py)

Recursive Fiedler bisection: always splits the leaf with the **smallest** Fiedler value (most weakly connected). Uses `scipy.linalg.eigh` with `subset_by_index=[0,1]` for efficiency.

## Typical Usage

```python
import sys; sys.path.insert(0, '/workspace/project')
from data.load_data import get_synthetic_panel, compute_log_returns
from src.utils.math_utils import exponential_decay_matrix
from src.mingle.model import MINGLEModel, MINGLEConfig
from src.mingle.covariance import representation_covariance
from src.mingle.adaptive_cutv import adaptive_cutv, contagion_cut_weights, compute_leaf_capital_allocation

panel = get_synthetic_panel()           # 50 assets, 504 days
X = compute_log_returns(panel).values.T  # 50 x 503
Omega = exponential_decay_matrix(X.shape[1])
state = MINGLEModel().fit(X, Omega)
Sigma, _, _ = representation_covariance(state.B, state.F, X, Omega)
leaves, _ = adaptive_cutv(Sigma, C=24)
w = contagion_cut_weights(leaves, state.W, X.shape[0])
```
