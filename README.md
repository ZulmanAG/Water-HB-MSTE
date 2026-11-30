# Hierarchical Bayesian Multi-Scale Target Encoding (HB-MSTE) for Spatial-Temporal Water Deficit Prediction

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Research: Water Resources](https://img.shields.io/badge/Domain-Hydrology%20%26%20Spatial%20ML-brightgreen.svg)]()

This repository contains the official implementation, experimental benchmarks, and hydraulic network topology models for **Hierarchical Bayesian Multi-Scale Target Encoding (HB-MSTE)** and **Network-Constrained Hierarchical Bayes (NC-HBTE)** applied to regional municipal water deficit prediction.

---

## 🌟 Key Features

1. **Three-Scale Bayesian Partial Pooling**:
   $$\text{Global Mean } (\hat{\mu}) \longrightarrow \text{Emirate Prior } (\hat{\theta}_e) \longrightarrow \text{Zone Prior } (\hat{\theta}_{e,z})$$
   Overcomes spatial aggregation bias and high-cardinality overfitting in regional distribution networks.
2. **Closed-Form REML Estimation**:
   Evaluates two-tier variance components $(\sigma^2, \tau_e^2, \tau_z^2)$ via the Sherman-Morrison matrix inversion lemma in linear time $\mathcal{O}(Z)$, eliminating negative variance clipping.
3. **Leakage-Free Cross-Fitting Architecture**:
   Evaluated strictly across four operational generalization scenarios (Scenario A: Temporal Forecasting; Scenario B: Ungauged Zones; Scenario C: Unseen Regional Transfer; Scenario D: Spatio-Temporal Holdout).
4. **Hydraulic Network Graph Integration (NC-HBTE)**:
   Integrates water transmission and distribution pipeline topology via Hazen-Williams capacity-weighted Graph Laplacians ($\mathbf{L} = \mathbf{D} - \mathbf{W}$) for continuous hydraulic spatial smoothing.
5. **Rigorous Statistical Diagnostics**:
   Includes Moran's $I$ spatial residual autocorrelation tests, Harvey-Leybourne-Newbold (HLN) finite-sample significance testing, and Space-Time Block Bootstrapping.

---

## 📂 Repository Structure

```
├── operational_forecasting_system.py # Turnkey Industrial Decision-Support & Dispatch CLI
├── water_deficit_experiment.py       # Main experimental engine (Scikit-Learn estimator, CV, SHAP)
├── pipeline_topology_generator.py    # Generates 7-Emirates, 100-Zones WDN hydraulic graph
├── pipeline_network_topology.inp     # Official EPANET 2.2 model file (112 nodes, 183 pipes)
├── pipeline_hydraulic_adjacency.csv  # 100x100 zone hydraulic conductivity adjacency matrix
├── pipeline_graph_laplacian.csv      # 100x100 hydraulic Graph Laplacian matrix
├── data_loader.py                    # Production data ingestion & integrity validation
├── template_real_water_data.csv      # CSV template for real utility datasets
├── requirements.txt                  # Python dependencies
└── README.md                         # Documentation
```

---

## 🚀 Quickstart

### 1. Installation

```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>
pip install -r requirements.txt
```

### 2. Run the Benchmark & Verification Suite

To run the complete benchmark suite comparing Models A through H across Scenarios A–D with unit tests and SHAP analysis:

```bash
python water_deficit_experiment.py
```

### 3. Generate or Inspect Hydraulic Pipeline Topologies

To rebuild or inspect the EPANET `.inp` hydraulic model and Graph Laplacian matrices:

```bash
python pipeline_topology_generator.py
```

### 4. Ingest Real Utility Data

To validate and load your real water consumption and deficit CSV file (e.g. from DEWA, TRANSCO, or Etihad WE):

```python
from data_loader import load_and_validate_real_dataset
from water_deficit_experiment import run_ablation_benchmark

# Validate and load CSV
df_real = load_and_validate_real_dataset("your_utility_data.csv")

# Run leakage-free spatial-temporal benchmark
benchmark_results, _ = run_ablation_benchmark(df_real, scenario='scenario_a')
```

### 5. Automated Operational Decision-Support (Control Room Mode)

For control room engineers needing multi-horizon forward deficit projections, risk classification, and dispatch bulletins:

```bash
# Run forward forecasting for next 4 periods (generates CSV forecast + control room bulletin)
python operational_forecasting_system.py --horizon 4

# Or supply custom SCADA CSV
python operational_forecasting_system.py --data your_scada_data.csv --horizon 4
```

Outputs:
* `operational_deficit_forecast.csv`: Zone-level forecasts with 95% Confidence Intervals & Risk Classification (`NORMAL`, `WARNING`, `CRITICAL`).
* `control_room_summary.txt`: Executive Dispatch Bulletin listing high-priority DMAs and pumping recommendations.

---

## 📊 Summary Benchmark Results (Scenario D: Unseen Future Zones)

| Model Architecture | Global RMSE | Macro RMSE | Worst-Group RMSE (Equity) |
| :--- | :---: | :---: | :---: |
| Model A (Hist Only) | 3.0814 | 3.0779 | 3.9878 |
| Model B (Hist + Climate) | 2.7310 | 2.6813 | 3.6546 |
| Model C (Flat Zone Target Encoding) | 3.0013 | 2.9960 | 4.6761 *(Catastrophic Breakdown)* |
| **Model F (HB-MSTE Empirical Bayes)** | **2.6514** | **2.7237** | **2.8716** *(38.6% error reduction)* |
| **Model G (HB-MSTE REML)** | **2.6703** | **2.7317** | **2.9790** |
| Model H (NC-HBTE Graph Laplacian) | 2.8758 | 2.8298 | 3.3977 |

---

## 📜 Citation

If you use this codebase or methodology in your research, please cite:

```bibtex
@article{hbmste2026water,
  title={Hierarchical Bayesian Multi-Scale Target Encoding for Spatial-Temporal Water Deficit Prediction in Regional Distribution Networks},
  author={Multidisciplinary Research Team},
  journal={Working Paper / In Review},
  year={2026}
}
```

## 📄 License
This project is licensed under the MIT License.
