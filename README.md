# RabTech Academy AI/ML Internship — Tasks 2–6

End-to-end, reproducible ML engineering deliverables for RabTech Academy's AI/ML internship (Tasks 2–6; Task 1 is already approved on the portal).

> **Starter Files Preserved:** `customer-churn-training.csv` (12 rows) and `responsible-data-card-template.htm` are preserved untouched in the repository root. Note that `responsible-data-card-template.htm` is an HTML SPA landing page from `https://rabtechacademy.in/` rather than a Markdown template, so Task 2's Responsible Data Card was authored directly with explicit documentation of knowns vs. unknowns.

---

## Repository Structure

```text
rabtech-internship/
├── customer-churn-training.csv                  # Preserved RabTech starter CSV (12 rows)
├── responsible-data-card-template.htm           # Preserved starter file (HTML SPA fallback)
├── src/
│   ├── __init__.py
│   └── churn_pipeline.py                        # Shared leak-free sklearn preprocessing Pipeline
├── artifacts/
│   ├── champion_model.joblib                    # Serialized Task 4 champion Pipeline (LogisticRegression)
│   └── model_metadata.json                      # Provenance, CV/test metrics, decision thresholds
├── task-2-ml-framing/
│   ├── problem-framing-memo.md                  # Decision, target, unit of obs, action window, costs, rollback
│   ├── responsible-data-card.md                 # Provenance, consent, sensitive/proxy attributes, leakage
│   ├── risk-register.md                         # Prioritized risks, mitigations, and triggers
│   └── baseline_churn_check.ipynb               # Executed N=12 inspection, rule baseline & LOOCV diagnostic
├── task-3-feature-engineering/
│   └── feature_engineering_pipeline.ipynb       # Executed Telco Churn preprocessing & MI/RF feature importance
├── task-4-modeling-tuning/
│   └── modeling_and_tuning.ipynb                # Executed 4-model GridSearchCV (5-fold StratifiedKFold) & curves
├── task-5-nlp-text-classifier/
│   └── nlp_text_classifier.ipynb                # Executed PyTorch TF-IDF MLP with BatchNorm, Dropout & EarlyStopping
├── task-6-inference-api/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py                              # FastAPI service (/health, /model-info, /predict)
│   │   └── schemas.py                           # Strict Pydantic v2 request/response contracts
│   ├── tests/
│   │   └── test_api.py                          # 12 pytest tests (schema, status codes, imputation, abstention)
│   ├── Dockerfile                               # Container build with pinned dependencies & non-root user
│   ├── requirements-api.txt                     # Pinned production API dependencies
│   └── README.md                                # Task 6 API & deployment guide
└── README.md                                    # Project overview & end-to-end architecture
```

---

## End-to-End Architecture

```mermaid
flowchart LR
    A["Task 2: Framing & Governance\n(Starter CSV N=12 + Risk Register)"] --> B["Task 3: Leak-Free Preprocessing\nsrc/churn_pipeline.py\n(OpenML 42178, 80/20 Split)"]
    B --> C["Task 4: 4-Model Stratified CV\nGridSearchCV -> Champion Selection\n(artifacts/champion_model.joblib)"]
    C --> D["Task 6: FastAPI Inference Service\nPOST /predict + Abstention Routing\n(Docker + 12/12 pytest)"]
    E["Task 5: PyTorch NLP Classifier\nUCI SMS Spam (CC BY 4.0)\nTF-IDF + BatchNorm/Dropout MLP"]
```

---

## Verified Results Summary by Task

### Task 2 — ML Problem Framing & Responsible Data Card (`task-2-ml-framing/`)
- **Starter Data Audit (`customer-churn-training.csv`):** 12 rows, 7 columns, 0 missing values, `churned`: 5 positive (`41.67%`) / 7 negative (`58.33%`), no snapshot timestamp or collection provenance.
- **ML Justification Decision:** ML is justified in principle for churn prioritization at scale ($\ge 2{,}000$ point-in-time-correct snapshots), **but NOT justified for deployment on the 12-row starter CSV alone**.
- **Non-ML Rule Baseline (`last_login_days >= 12 OR support_tickets >= 3`):** `1.0000` accuracy / precision / recall / F1 on the 12-row sample (`[[7, 0], [0, 5]]`), matching LOOCV Logistic Regression (`1.0000` ROC-AUC), confirming a deterministic rule suffices for Phase 1 while real historical data is collected.
- **Governance:** Explicit INR error-cost framing ($C_{\text{FN}} \gg C_{\text{FP}}$), abstention band `[0.40, 0.65)` and missing-history human review policy, drift monitoring, and rollback triggers.

### Task 3 — Feature Engineering & Preprocessing Pipeline (`task-3-feature-engineering/`)
- **Benchmark Dataset:** OpenML Telco Customer Churn (`data_id=42178`, `7,043` rows, `19` raw features + `Churn` target at `26.54%` positive rate, `11` missing `TotalCharges` values after numeric coercion for `tenure == 0`).
- **Leakage Prevention:** Stratified `80/20` `train_test_split` (`5,634` train / `1,409` test) executed strictly **before** any imputation, scaling, encoding, or importance analysis.
- **Reusable Pipeline (`src/churn_pipeline.py`):** Row-wise stateless domain features (`charges_per_tenure`, `spend_delta`, `num_addon_services`, `is_new_customer`, `is_month_to_month`, `has_fiber_internet`) + `ColumnTransformer` (`SimpleImputer` + `StandardScaler` for numerics; `SimpleImputer` + `OneHotEncoder` [51 features] or cross-fitted `TargetEncoder` [25 features]), `0` NaNs remaining post-transform.
- **5-Fold CV ROC-AUC Comparison:** `0.8480 ± 0.0118` (`OneHotEncoder`) vs. `0.8457 ± 0.0107` (`TargetEncoder`) with `LogisticRegression`.
- **Feature Importance (Train Split Only):** Mutual Information & Random Forest Gini rankings computed strictly on the training split.

### Task 4 — Supervised Modeling, Tuning & Champion Selection (`task-4-modeling-tuning/`)
All four distinct architectures were wrapped in the `src/churn_pipeline.py` `Pipeline` and tuned via `GridSearchCV` with 5-fold `StratifiedKFold(shuffle=True, random_state=42)`. The champion was selected strictly by **validation (CV) ROC-AUC**:

| Model Architecture | CV ROC-AUC (5-Fold) | CV F1 | Test ROC-AUC | Test PR-AUC | Test F1 | Test Precision | Test Recall | Test Accuracy | Test Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LogisticRegression (Champion)** | **0.8480** (±0.0119) | **0.5914** | 0.8460 | 0.6590 | 0.5908 | 0.6601 | **0.5348** | 0.8034 | 0.1358 |
| HistGradientBoosting | 0.8475 (±0.0098) | 0.5855 | **0.8466** | 0.6606 | **0.5916** | 0.6747 | 0.5267 | **0.8070** | **0.1347** |
| RandomForest | 0.8473 (±0.0097) | 0.5611 | 0.8439 | **0.6650** | 0.5633 | **0.6899** | 0.4759 | 0.8041 | 0.1368 |
| SVC (RBF + Calibrated) | 0.8130 (±0.0190) | 0.5582 | 0.8090 | 0.6416 | 0.5616 | 0.6742 | 0.4813 | 0.8006 | 0.1420 |

- **Serialized Champion Artifacts:** `artifacts/champion_model.joblib` (9,882 bytes) and `artifacts/model_metadata.json`.

### Task 5 — Deep Learning NLP Text Classifier (`task-5-nlp-text-classifier/`)
- **Cited Dataset:** UCI SMS Spam Collection (Almeida, Gómez Hidalgo, & Yamakami, 2012; DOI: `10.24432/C5CC84`; License: **CC BY 4.0**).
- **Leakage Control:** Raw `5,572` rows (`4,825` ham / `747` spam) deduplicated to `5,169` unique SMS texts (`4,516` ham / `653` spam) before stratified `70/15/15` splitting (`3,618` train / `775` val / `776` test). `TfidfVectorizer(max_features=5000, ngram_range=(1, 2), sublinear_tf=True, min_df=2)` fitted on training split only.
- **PyTorch Architecture (`SMSClassifierMLP` on CUDA):** `Linear(5000 -> 256) -> BatchNorm1d -> ReLU -> Dropout(0.4) -> Linear(256 -> 64) -> BatchNorm1d -> ReLU -> Dropout(0.3) -> Linear(64 -> 2)` with `AdamW(lr=1e-3, weight_decay=1e-4)` and **Early Stopping** (`patience=5`, stopped at epoch 24, restored best epoch 19 with `val_loss=0.0546`, `val_acc=0.9806`).
- **Held-Out Test Metrics (`N = 776`):** Accuracy `0.9884`, Precision `0.9588`, Recall `0.9490`, F1 `0.9538`, ROC-AUC `0.9898`.
- **Unseen Sample Confidences:** Tested 6 unseen messages (spam promos/phishing predicted `spam` at `0.9931–0.9999` confidence; normal messages and benign OTP alert predicted `ham` at `0.9247–0.9990` confidence).

### Task 6 — Real-Time FastAPI Inference Service (`task-6-inference-api/`)
- **Endpoints:** `GET /health`, `GET /model-info`, `POST /predict`.
- **Abstention Integration:** Applies Task 2's operational routing (`intervene` if $p \ge 0.65$, `human_review_abstain` if $0.40 \le p < 0.65$ or `TotalCharges is None`, `no_action` if $p < 0.40$).
- **Verification:** `12/12` `pytest` tests passed (`3.50s`), live `uvicorn` HTTP smoke test passed, and Docker image `rabtech-churn-api:1.0.0` built and verified live (`GET /health` -> `200`, `GET /model-info` -> `200`, `POST /predict` -> `200` / `422`).
- **See [`task-6-inference-api/README.md`](task-6-inference-api/README.md)** for full API schema, curl/PowerShell examples, and Docker instructions.

---

## Reproducing Locally

```powershell
# 1. Create virtual environment (or use an existing Python 3.13 environment with ML packages)
py -3.13 -m venv .venv --system-site-packages
.\.venv\Scripts\python.exe -m pip install -r task-6-inference-api\requirements-api.txt pytest

# 2. Execute notebooks (re-generates artifacts/champion_model.joblib & metadata)
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace task-2-ml-framing\baseline_churn_check.ipynb
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace task-3-feature-engineering\feature_engineering_pipeline.ipynb
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace task-4-modeling-tuning\modeling_and_tuning.ipynb
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace task-5-nlp-text-classifier\nlp_text_classifier.ipynb

# 3. Run API test suite and start FastAPI server
.\.venv\Scripts\python.exe -m pytest task-6-inference-api\tests\test_api.py -v
.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir task-6-inference-api --host 127.0.0.1 --port 8000
```

## Known Limitations
1. **Benchmark vs. Production Domain:** Tasks 3, 4, and 6 use the public OpenML Telco Customer Churn benchmark (`data_id=42178`) because RabTech's `customer-churn-training.csv` contains only 12 rows. Model weights must be retrained on consented internal RabTech snapshots before production use.
2. **Starter Template Note:** `responsible-data-card-template.htm` in the repository root is an HTML SPA fallback from `rabtechacademy.in` rather than a Markdown template; Task 2's data card documents this and marks unknown provenance fields explicitly.
