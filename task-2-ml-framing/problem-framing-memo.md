# Task 2 — ML Problem Framing Memo: Subscription Customer Churn

**Workspace Starter File Inspected:** `customer-churn-training.csv` (12 rows, 7 columns)  
**Companion Benchmark (Tasks 3, 4, 6):** OpenML Telco Customer Churn (`data_id=42178`, 7,043 rows, 20 columns)

---

## 1. Decision & Whether ML Is Justified

### Real Business Decision
Every billing cycle, the Customer Success / Retention team must decide **which active paying subscribers should receive a proactive retention outreach** (such as a priority support check-in, onboarding session, or targeted renewal offer) before they cancel.

### Is ML Justified?
- **For the 12-row starter dataset (`customer-churn-training.csv`) alone: NO.**  
  With only $N = 12$ rows (5 churned, 7 retained), training or deploying a machine learning model is **not justified**. Three simple variables (`plan_type == "Basic"`, `last_login_days >= 12`, and `support_tickets >= 3`) each individually separate all 12 rows in-sample. An ML model fitted on 12 observations has high variance, uncalibrated probabilities, and cannot reliably generalize.
- **For the broader retention problem once sufficient historical data is available: YES (staged conditional go).**  
  When operating over thousands of subscribers with heterogeneous plans, usage decay curves, payment methods, and support histories, a calibrated probability score outperforms static heuristics by ranking intervention priority under limited retention-team capacity and budget.
- **Staged Recommendation:**
  1. **Phase 1 (Current starter data):** Deploy a **deterministic non-ML rule baseline** (`last_login_days >= 12 OR support_tickets >= 3`) and log every trigger, outreach action, and 30-day outcome.
  2. **Phase 2 (Tasks 3–4 & 6 engineering proof-of-concept):** Build, validate, and serve the full ML pipeline on the 7,043-row OpenML Telco Customer Churn benchmark (`data_id=42178`) so the architecture is production-ready once sufficient internal data is collected (recommended minimum: $\ge 2{,}000$ point-in-time-correct customer-month snapshots covering at least 3–6 billing cycles).

---

## 2. Problem Specification

| Dimension | Definition | Notes & Unknowns in Starter File |
| :--- | :--- | :--- |
| **Unit of Observation** | One active subscriber account at snapshot timestamp $T_0$ (customer-month record keyed by `customer_id` + `snapshot_date`) | `customer-churn-training.csv` contains only `customer_id` (`C001`–`C012`) with **no timestamp column** (`snapshot_date` is unknown). |
| **Target (`churned`)** | Binary indicator: `1` if the customer voluntarily cancels or fails to renew within the prediction horizon $(T_0, T_0 + 30\text{ days}]$; `0` otherwise | Exact operational definition of `churned` (voluntary cancel vs. involuntary non-payment vs. pause) and horizon length are **unknown** in the starter CSV. |
| **Features (at $T_0$)** | `tenure_months`, `support_tickets` (trailing 30/90 days), `monthly_spend_inr`, `last_login_days`, `plan_type` | Aggregation windows for `support_tickets` and currency/tax basis for `monthly_spend_inr` are **unknown**. |
| **Action Window** | **14 to 30 days prior to renewal** (trigger outreach at $T_0$ so Customer Success can intervene at least 7–14 days before the next billing date) | Assumes monthly INR billing (`499`, `799`, `999`, `1299`, `1499` INR); actual billing cycle dates are **unknown**. |
| **Non-ML Baseline** | Trigger retention outreach if `last_login_days >= 12` OR `support_tickets >= 3` (or `plan_type == "Basic"` AND `tenure_months <= 8`) | Evaluated in `baseline_churn_check.ipynb`; achieves 12/12 in-sample on the 12-row starter file (caveat: tiny sample). |

---

## 3. Business & Model Metrics with Explicit Error Costs

Because retention outreach is cheaper than losing an active subscriber, **False Negatives (missed churners) cost substantially more than False Positives (unnecessary outreach)**, unless outreach involves large cash discounts.

### Explicit Cost Assumptions (Illustrative INR Unit Economics — Marked Where Assumed)
- **Known from starter CSV:** Monthly subscription tiers observed in `monthly_spend_inr` are `499`, `799`, `999`, `1299`, and `1499` INR (median `999` INR, mean `932.33` INR across the 12 rows).
- **Unknowns (require finance confirmation before production thresholding):** Gross margin %, average remaining customer lifetime if retained, outreach labor cost, discount cost, and save rate (uplift) of retention outreach.
- **Working Cost Matrix (for threshold design, assuming non-discount Customer Success check-in):**
  - **True Positive (TP):** Correctly flag an at-risk subscriber $\rightarrow$ incur outreach cost $C_{\text{outreach}}$ (estimated e.g. ₹100–₹250 in agent time/incentive) with expected saved LTV proportional to remaining months $\times$ `monthly_spend_inr`.
  - **False Positive (FP):** Flag a subscriber who would have stayed $\rightarrow$ wasted outreach cost $C_{\text{FP}} \approx C_{\text{outreach}}$ plus minor annoyance risk (low if non-intrusive support check-in; high if blanket discounts are given to loyal users).
  - **False Negative (FN):** Miss a subscriber who churns $\rightarrow$ lost future revenue $C_{\text{FN}} \approx \text{expected remaining margin}$ (e.g., 3–6 months of `monthly_spend_inr` $\approx$ ₹1,500–₹6,000+ depending on plan).
  - **Cost Ratio:** $C_{\text{FN}} \gg C_{\text{FP}}$ (roughly $5\text{–}20\times$ higher), justifying optimizing **Recall at acceptable Precision**, **PR-AUC / ROC-AUC** for ranking, **F2 / F1**, and **Expected Cost / Net Retention Uplift** rather than raw accuracy.

### Metric Selection
- **Primary Ranking / Validation Metric:** **ROC-AUC** (threshold-independent discrimination) alongside **PR-AUC** (sensitive to positive class prevalence).
- **Primary Operating-Point Metric:** **Recall** and **F1-score** (or cost-weighted F-beta) at the chosen decision threshold $\tau$, plus **Brier Score / Calibration Curve** because Task 6 returns probabilities used for action tiers.
- **Business KPIs (post-deployment):** 30-day retained revenue uplift vs. randomized holdout control group, outreach acceptance rate, and false-alarm complaint rate.

---

## 4. Abstention, Human Review, Monitoring, and Rollback Design

### Abstention & Human Review Policy
Instead of forcing a binary decision on every score, predictions are partitioned into three operational bands:
1. **High-Risk Auto-Action ($p_{\text{churn}} \ge 0.65$):** Route directly to proactive retention workflow.
2. **Abstention / Human Review Band ($0.40 \le p_{\text{churn}} < 0.65$) OR Input Anomaly:** Route to a Customer Success specialist for manual account check when:
   - Predicted probability falls in the uncertain middle band $[0.40, 0.65)$, **or**
   - Required historical fields are missing (e.g., new account with `tenure == 0` / missing `TotalCharges`), **or**
   - Input numeric features fall outside training distribution bounds (out-of-range `MonthlyCharges` or unseen schema version).
3. **Low-Risk ($p_{\text{churn}} < 0.40$):** No automated retention intervention; monitor passively.

### Monitoring Plan
- **Data & Schema Quality:** Track missingness rate, invalid enum rate, and input distribution shifts (Population Stability Index / KS test on `tenure`, `MonthlyCharges`, `last_login_days`).
- **Prediction & Calibration Drift:** Weekly tracking of mean predicted churn probability vs. historical base rate, plus abstention rate (`human_review_abstain` share).
- **Delayed Ground-Truth Evaluation:** Reconcile predictions against actual 30-day renewal outcomes once the action window closes; compute rolling ROC-AUC, Recall, Precision, and Brier Score.

### Rollback Conditions (Immediate Revert to Non-ML Rule Baseline)
Automatically or manually disable ML routing and fall back to the deterministic non-ML rule baseline if any of the following triggers occur:
1. **Data Pipeline Failure / Leakage:** Missing critical features exceed 5% of daily requests or schema validation errors spike above 1%.
2. **Performance Degradation:** Rolling 30-day Precision drops below 40% (causing agent queue saturation) OR Recall drops below the non-ML baseline on the control cohort.
3. **Severe Drift or Miscalibration:** PSI $> 0.25$ on top-3 features (`Contract`, `tenure`, `MonthlyCharges`) or mean predicted probability diverges from realized churn rate by $> 10$ percentage points.
4. **Operational Harm:** Customer opt-out/complaint rate in the intervened cohort exceeds 2% or API p95 latency exceeds SLA (e.g. 250 ms) with failed health checks.
