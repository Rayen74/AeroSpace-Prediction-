# ✈️ Aerospace Predictive Maintenance via Custom Time-Series Transformer

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.x-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Gradient%20Boosting-1565C0?style=for-the-badge)](https://xgboost.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Interactive%20Dashboard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)

> **End-to-End Prognostics and Health Management (PHM) Pipeline:** Designing and implementing a **from-scratch Encoder-Only Time-Series Transformer** in pure PyTorch (without high-level `nn.TransformerEncoderLayer` wrappers) to predict the **Remaining Useful Life (RUL)** of aircraft turbofan engines on the **NASA CMAPSS (`FD001`)** benchmark, complete with classical ML/DL baselines, self-attention explainability, and a real-time Streamlit monitoring dashboard.

---

## 📑 Table of Contents

1. [🎯 Problem Statement & Motivation](#-problem-statement--motivation)
2. [🛰️ Dataset Overview: NASA CMAPSS (`FD001`)](#️-dataset-overview-nasa-cmapss-fd001)
3. [⚙️ Data Engineering & Preprocessing Pipeline](#️-data-engineering--preprocessing-pipeline)
4. [🧠 Model Architecture: From-Scratch Time-Series Transformer](#-model-architecture-from-scratch-time-series-transformer)
5. [📊 Evaluation Metrics & Benchmark Results](#-evaluation-metrics--benchmark-results)
6. [🔍 Model Explainability via Self-Attention Maps](#-model-explainability-via-self-attention-maps)
7. [🗂️ Project Repository Structure](#️-project-repository-structure)
8. [🚀 Installation & Step-by-Step Execution](#-installation--step-by-step-execution)
9. [🖥️ Interactive Streamlit Dashboard](#️-interactive-streamlit-dashboard)
10. [🔮 Future Roadmap](#-future-roadmap)

---

## 🎯 Problem Statement & Motivation

In modern aviation, unexpected engine failures cause severe safety hazards, flight delays, and prohibitive unscheduled maintenance costs. **Prognostics and Health Management (PHM)** addresses this challenge by continuously monitoring multivariate telemetry sensors (temperatures, pressures, fan speeds, fuel flow) to estimate the **Remaining Useful Life (RUL)** — the exact number of operational flight cycles remaining before a turbofan engine reaches critical degradation.

### Why Build a Custom Transformer *From Scratch*?
While Recurrent Neural Networks (LSTM/GRU) process time series sequentially — suffering from vanishing gradients and slow step-by-step recurrence — **Self-Attention** models all historical time steps in parallel, capturing both gradual wear trends and sudden sensor anomalies across a sliding operational window. Implementing every building block manually (`PositionalEncoding`, `MultiHeadSelfAttention`, `CustomEncoderBlock`) ensures complete architectural control, native extraction of attention weights for physical interpretability, and zero black-box abstractions.

---

## 🛰️ Dataset Overview: NASA CMAPSS (`FD001`)

The experiments are conducted on the **Commercial Modular Aero-Propulsion System Simulation (CMAPSS)** dataset provided by the NASA Ames Prognostics Center of Excellence.

| Subset Property | `FD001` Specification |
| :--- | :--- |
| **Training Trajectories** | `100` complete Run-to-Failure engines (`20,631` flight cycles) |
| **Test Trajectories** | `100` truncated engine trajectories (`13,096` flight cycles) |
| **Operating Conditions** | `1` regime (Sea Level) |
| **Fault Modes** | `1` primary failure mode (High-Pressure Compressor — HPC Degradation) |
| **Raw Features per Cycle** | `26` columns (`unit_id`, `time_cycles`, `3` operational settings, `21` physical sensors) |
| **Missing Values** | `0` (`NaN`-free) |

### Feature Selection via Exploratory Data Analysis (EDA)
Through variance and correlation analysis (`notebooks/01_eda_fd001.ipynb`), features exhibiting zero or discrete step-noise variance (`std < 1e-5` or invariant across life cycles) were removed:
* **Dropped (`12` columns):** `op_setting_1`, `op_setting_2`, `op_setting_3`, and constant/quasi-constant sensors `sensor_1`, `sensor_5`, `sensor_6`, `sensor_10`, `sensor_16`, `sensor_18`, `sensor_19`.
* **Retained (`14` informative sensors):** `sensor_2`, `sensor_3`, `sensor_4`, `sensor_7`, `sensor_8`, `sensor_9`, `sensor_11`, `sensor_12`, `sensor_13`, `sensor_14`, `sensor_15`, `sensor_17`, `sensor_20`, `sensor_21`.

---

## ⚙️ Data Engineering & Preprocessing Pipeline

To guarantee strict scientific rigor and **prevent data leakage**, the preprocessing pipeline (`src/dataset.py`) executes the following steps in order:

1. **Piecewise Linear RUL Target Formulation:**
   For each training engine with failure cycle $T_{\max}$, the true remaining life at cycle $t$ is computed and capped at $R_{\text{cap}} = 125$ cycles (reflecting normal healthy operation prior to fault onset):
   $$\text{RUL}(t) = \min\left(T_{\max} - t,\; 125\right)$$

2. **Engine-Level Train / Validation Split (`80 / 20`):**
   Engines are split strictly by `unit_id` (`80` engines for training, `20` engines for validation) **prior** to windowing, ensuring no overlapping flight windows leak between splits.

3. **Leak-Free Min-Max Normalization:**
   A `MinMaxScaler` scaling features to $[-1, 1]$ is fitted **exclusively on the 80 training engines**, serialized to `data/processed/scaler.pkl`, and applied to validation and test sets.

4. **Sliding Window Sequence Generation:**
   Each engine's multivariate time series is segmented into overlapping windows of length $L = 30$ cycles with stride $1$:
   * **Input Tensor ($X$):** Matrix of shape $(L, F) = (30, 14)$.
   * **Target Scalar ($y$):** $\text{RUL}(t)$ at the final cycle of the window.
   * **Resulting Splits:** `X_train: (14241, 30, 14)` | `X_val: (3490, 30, 14)` | `X_test: (100, 30, 14)` (last window per test engine).

---

## 🧠 Model Architecture: From-Scratch Time-Series Transformer

Because RUL estimation maps an input sequence $(30, 14)$ to a single continuous scalar $\widehat{\text{RUL}} \in \mathbb{R}$, an **Encoder-Only Transformer** architecture (`src/transformer.py`) is used rather than a heavy sequence-to-sequence Encoder-Decoder (such as Informer).

```text
Input: Sliding Window X ∈ ℝ^(30 × 14)
   │
   ▼
[ Linear Input Projection ] ────────────► Z_0 ∈ ℝ^(30 × 64)
   │
   ▼  (+) Sinusoidal Positional Encoding PE ∈ ℝ^(30 × 64)
   │
┌──┴────────────────────────────────────────────────────┐
│  CUSTOM ENCODER BLOCK (Stacked N = 2 times)           │
│                                                       │
│  1. Multi-Head Self-Attention (h = 4 heads, d_k = 16) │
│     Q = X·W_Q,  K = X·W_K,  V = X·W_V                 │
│  2. Residual Connection + LayerNorm + Dropout (0.1)   │
│  3. Position-Wise FFN: Linear(64→256) → GELU → (256→64)│
│  4. Residual Connection + LayerNorm + Dropout (0.1)   │
└──┬────────────────────────────────────────────────────┘
   │
   ▼
[ Temporal Global Average Pooling ] ────► h_pool ∈ ℝ^(64)
   │
   ▼
[ Regression Head: Linear(64→32) → GELU → Linear(32→1) ]
   │
   ▼
Output: Predicted RUL (Scalar)
```

### Mathematical Formulation

1. **Sinusoidal Positional Encoding:**
   Injects chronological order into parallel token representations for position $pos \in [0, L-1]$ and dimension index $i$:
   $$PE_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right), \qquad PE_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right)$$

2. **Scaled Dot-Product & Multi-Head Self-Attention:**
   For each attention head $j \in \{1, \dots, h\}$ with $d_k = d_{\text{model}} / h$:
   $$\text{Attention}(Q_j, K_j, V_j) = \text{softmax}\left(\frac{Q_j K_j^T}{\sqrt{d_k}}\right) V_j$$
   $$\text{MultiHead}(X) = \text{Concat}(\text{head}_1, \dots, \text{head}_h) W^O$$

3. **Training Objective & Regularization:**
   Trained with **Huber Loss** ($\delta = 10.0$) for robustness against early-cycle variance, **AdamW** ($\text{lr} = 10^{-3}$, $\text{weight\_decay} = 10^{-4}$), gradient norm clipping (`max_norm = 1.0`), `ReduceLROnPlateau` scheduling, and validation-monitored **Early Stopping**.

---

## 📊 Evaluation Metrics & Benchmark Results

### 1. Official NASA PHM Evaluation Metrics (`src/metrics.py`)

* **Root Mean Squared Error (RMSE):**
  $$\text{RMSE} = \sqrt{\frac{1}{N} \sum_{i=1}^{N} \left(\widehat{\text{RUL}}_i - \text{RUL}_i\right)^2}$$

* **NASA Asymmetric Scoring Function ($S$-Score):**
  In aviation maintenance, **late predictions** ($d_i = \widehat{\text{RUL}}_i - \text{RUL}_i \ge 0$, predicting more life remaining than reality) pose severe safety risks and are penalized exponentially more heavily than early conservative alerts ($d_i < 0$):
  $$S = \sum_{i=1}^{N} s_i, \qquad s_i = \begin{cases} e^{-\frac{d_i}{13}} - 1 & \text{if } d_i < 0 \quad \text{(Early alert — safe)} \\ e^{\frac{d_i}{10}} - 1 & \text{if } d_i \ge 0 \quad \text{(Late alert — hazardous)} \end{cases}$$
  *(Lower values indicate superior performance for both RMSE and $S$-Score).*

---

### 2. Hyperparameter Tuning Results (Custom Transformer)

| Window ($L$) | Latent Dim ($d_{\text{model}}$) | Encoder Blocks ($N$) | Best Val RMSE | Test RMSE (Cycles) | NASA $S$-Score |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **`30`** | **`64`** | **`2`** | **`12.284`** | **`14.3339`** | **`375.57`** |
| `30` | `128` | `2` | `12.603` | `15.0078` | `513.19` |
| `30` | `128` | `3` | `12.707` | `14.9468` | `518.36` |
| `30` | `64` | `3` | `12.708` | `15.2227` | `439.65` |

> **Key Takeaway:** On `FD001` (`14,241` training sequences), a compact 2-layer architecture ($d_{\text{model}}=64, N=2$) generalizes best without overfitting, achieving a **12.28 cycle validation RMSE**.

---

### 3. Final Benchmark Comparison (`test_FD001.txt` — 100 Engines)

| Model Architecture | Paradigm | Test RMSE (Cycles) ↓ | NASA $S$-Score ↓ |
| :--- | :--- | :---: | :---: |
| **XGBoost Regressor** | Gradient Boosted Trees (Flattened $30 \times 14$) | `13.8040` | `314.53` |
| **LSTM Baseline (2-Layer)** | Recurrent Neural Network (`hidden_dim=64`) | `13.9161` | `392.25` |
| **Custom Transformer (Ours)** | **From-Scratch Encoder-Only Self-Attention** | **`14.3339`** | **`375.57`** |

* **Analysis:** The Custom Transformer achieves highly competitive accuracy (~`14.33` cycles RMSE across a 125-cycle horizon) and **outperforms the recurrent LSTM baseline on the safety-critical NASA $S$-Score (`375.57` vs. `392.25`)**, demonstrating fewer hazardous late predictions while providing full attention-weight interpretability.

---

## 🔍 Model Explainability via Self-Attention Maps

In `notebooks/02_attention_viz.ipynb`, attention matrices $A \in \mathbb{R}^{30 \times 30}$ from the final encoder layer (averaged across all 4 attention heads) are extracted to inspect how the network weighs historical flight cycles:

* **Healthy Engines ($\text{RUL} = 125$):** Attention weights remain broadly distributed across steady-state operating cycles.
* **Critical Engines ($\text{RUL} \le 15$):** Distinct high-intensity vertical attention bands emerge on specific anomalous transition cycles, revealing the exact moments where sensor drift (e.g., HPC exhaust temperature rise `sensor_4` and static pressure `sensor_11`) triggers the maintenance warning.

---

## 🗂️ Project Repository Structure

```text
aerospace-rul-transformer/
│
├── api/
│   └── main.py                         # Lightweight FastAPI inference server for Next.js
│
├── frontend/                           # Next.js (App Router) + TypeScript + Tailwind dashboard
│   └── src/
│       ├── app/                        # Root layout & main dashboard page
│       ├── components/                 # Sidebar, TurbofanVisual, FleetOverview, TelemetryChart, AttentionHeatmap
│       └── lib/                        # TypeScript types & FastAPI client
│
├── app/
│   └── streamlit_app.py                # Legacy Streamlit monitoring app
│
├── data/
│   ├── raw/                            # Original NASA CMAPSS FD001 files
│   │   ├── train_FD001.txt
│   │   ├── test_FD001.txt
│   │   └── RUL_FD001.txt
│   └── processed/
│       └── scaler.pkl                  # Fitted MinMaxScaler [-1, 1] artifact
│
├── models/
│   ├── best_transformer.pth            # Best Custom Transformer PyTorch weights
│   ├── best_transformer_config.json    # Optimal hyperparameters (L=30, d_model=64, N=2)
│   ├── lstm_baseline.pth               # Trained 2-layer LSTM baseline weights
│   └── xgboost_baseline.json           # Trained XGBoost baseline model
│
├── notebooks/
│   ├── 01_eda_fd001.ipynb              # Exploratory Data Analysis & sensor variance plots
│   └── 02_attention_viz.ipynb          # Benchmark evaluation, Run-to-Failure & Attention Heatmaps
│
├── src/
│   ├── __init__.py
│   ├── config.py                       # Centralized paths, sensor lists, and hyperparameters
│   ├── dataset.py                      # RUL clipping, leak-free split, scaling & sliding windows
│   ├── baselines.py                    # XGBoost & LSTM baseline training and evaluation (MLflow-tracked)
│   ├── mlflow_utils.py                 # Local SQLite MLflow configuration & reproducibility tags
│   ├── transformer.py                  # From-scratch PyTorch Transformer implementation
│   ├── metrics.py                      # RMSE & NASA Asymmetric S-Score functions
│   ├── train.py                        # Training loop, LR scheduler, Early Stopping & MLflow tuning
│   └── validation.py                   # Deepchecks data & model validation suites
│
├── tests/
│   ├── test_dataset_and_train.py       # Windowing & no-test-leakage tests
│   ├── test_mlflow_tracking.py         # MLflow local tracking & artifact logging tests
│   ├── test_unit_ci.py                 # Lightweight synthetic unit tests for CI
│   └── test_validation.py              # Deepchecks validation suite tests
│
├── .github/workflows/
│   └── ci.yml                          # GitHub Actions CI (syntax, Ruff, pytest, MLflow)
│
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 🚀 Installation & Step-by-Step Execution

### 1. Clone the Repository
```bash
git clone https://github.com/Mohamed-Neifar/aerospace-rul-transformer.git
cd aerospace-rul-transformer
```

### 2. Create & Activate a Virtual Environment
```bash
# Create virtual environment
python -m venv .venv

# Activate on Windows (Git Bash / CMD)
source .venv/Scripts/activate        # Git Bash
# .venv\Scripts\activate.bat         # Windows CMD

# Activate on Linux / macOS
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Run the Pipeline Modules
```bash
# Step A: Verify data preprocessing & sliding window shapes
python -m src.dataset

# Step B: Train & evaluate XGBoost and LSTM baselines
python -m src.baselines

# Step C: Train & tune the Custom Time-Series Transformer
python -m src.train
```

---

## 🛡️ Deepchecks Data & Model Validation

The repository integrates **Deepchecks** (`src/validation.py`) adapted specifically for `(N, 30, 14)` temporal sliding-window sequences:
* **Temporal Summary Representation:** Instead of naively flattening `(N, 30, 14)` into `420` autocorrelated columns, each window is summarized into per-sensor temporal statistics (`last`, `mean`, `std`, `delta`) while preserving `unit_id` and `window_end_cycle` as metadata.
* **Custom Checks:**
  * `TemporalMissingValuesCheck`: Detects `NaN`/missing values across temporal features and `RUL`.
  * `TemporalInvalidValuesCheck`: Detects `Inf`/`-Inf`, out-of-bounds scaled sensor values, and invalid `RUL` targets.
  * `TemporalFeatureDistributionCheck`: Tracks train-validation distribution shifts on temporal summary features.
  * `EngineLeakageCheck`: Verifies zero `unit_id` overlap between training and validation engines.
* **Independent Test Set:** `test_FD001` is kept strictly independent and is never used for tuning or repeated validation.

### Generate HTML Validation Reports

```bash
python -m src.validation
```

Reports are saved to `reports/deepchecks/`:
* `data_integrity_report.html`
* `train_val_validation_report.html`
* `model_evaluation_report.html`

> **Note:** Opening Deepchecks HTML reports directly via `file://` may show a blank page in some browsers due to local script/widget restrictions. Serve them over HTTP instead:
> ```bash
> python -m http.server 8000 --directory reports/deepchecks
> ```
> Then open `http://localhost:8000/` in your browser.

### Run Validation Tests

```bash
python -m pytest tests/test_dataset_and_train.py tests/test_validation.py -v
```

---

## 📈 MLflow Experiment Tracking

All Transformer tuning runs and baseline experiments (`XGBoost_Baseline`, `LSTM_Baseline`) are tracked locally in `mlflow.db` under the **`Aerospace-RUL-FD001`** experiment (`src/mlflow_utils.py`).

### Launch the Local MLflow Dashboard

```powershell
.venv\Scripts\mlflow.exe ui --backend-store-uri sqlite:///mlflow.db --port 5000 --workers 1
```

Open **http://127.0.0.1:5000** in your browser and select **`Aerospace-RUL-FD001`** to compare:
* All 6 Transformer hyperparameter configurations (`train_rmse`, `val_rmse`, `best_val_rmse`)
* Final independent test evaluation (`test_rmse`, `nasa_s_score`) on the best validation-selected Transformer
* `XGBoost_Baseline` and `LSTM_Baseline` runs, parameters, and saved model artifacts

---

## 🔄 Continuous Integration (GitHub Actions)

The workflow at `.github/workflows/ci.yml` runs automatically on `push` to `main`, `pull_request` to `main`, and `workflow_dispatch`:
1. **Environment Setup:** Python `3.12` with `pip` caching and `requirements.txt` + `ruff`.
2. **Code Quality:** `python -m compileall -q src tests` and lightweight `ruff check --select E9,F63,F7,F82 src tests`.
3. **Automated Testing:** Full `pytest` suite (including synthetic unit tests in `tests/test_unit_ci.py` and Deepchecks compatibility).
4. **MLflow Compatibility:** Isolated local SQLite tracking verification (`tests/test_mlflow_tracking.py`).

---

## 🖥️ Interactive Aerospace Dashboard (Next.js + FastAPI)

The project includes a modern **Next.js (App Router) + TypeScript** dashboard (`frontend/`) connected to the trained Custom Transformer via a lightweight **FastAPI** inference server (`api/main.py`).

### 1. Start the FastAPI ML Backend
```powershell
.venv\Scripts\uvicorn.exe api.main:app --host 127.0.0.1 --port 8000
```

### 2. Start the Next.js Frontend
```powershell
cd frontend
npm install
npm run dev
```

Open **http://localhost:3000** in your browser.

### Dashboard Features
* **Fleet Overview:** Live KPIs (Nominal / Warning / Critical counts, Fleet Test RMSE, NASA S-Score), Predicted vs. Actual RUL chart, and a clickable 100-engine health roster.
* **Engine Diagnostics (`Test ID 1 → 100`):** Animated turbofan health indicator, Predicted vs. Actual RUL error, configurable critical alert threshold (`10–60` cycles), and interactive sensor telemetry with the active Transformer window highlighted.
* **Attention & Explainability:** Interactive `L × L` self-attention heatmap from the final encoder layer (averaged across 4 heads) with cell-level hover inspection.

*(Legacy Streamlit interface remains available at `app/streamlit_app.py`.)*

---

## 🔮 Future Roadmap

* [ ] **Multi-Regime Generalization (`FD002` & `FD004`):** Extend preprocessing to incorporate operating-condition clustering (`op_setting_1..3`) before sensor normalization.
* [ ] **Probabilistic RUL Uncertainty:** Replace the point-prediction linear head with Monte Carlo Dropout or Quantile Regression to output 95% confidence intervals for flight safety planning.
* [ ] **Feature-Wise Attention (Dual Attention):** Add variable-level attention alongside temporal attention to rank individual sensor contributions dynamically per engine.

---

## 👨‍💻 Author

**Mohamed Neifar** — Computer Science Engineering Student (AI & Software Engineering)
* GitHub: [@Mohamed-Neifar](https://github.com/Mohamed-Neifar)
