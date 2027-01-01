# Task 2 — Responsible Data Card

> **Note on Workspace Starter Template:** The starter file `responsible-data-card-template.htm` in this repository was inspected and found to be a 9,365-byte HTML SPA landing page from `https://rabtechacademy.in/` rather than a Markdown template. It is preserved unmodified in the repository root, and this Responsible Data Card has been authored directly to cover every required governance dimension without assuming unverified facts.

---

## Part A: RabTech Starter Dataset (`customer-churn-training.csv`)

### 1. Dataset Overview & Provenance
| Field | Observed Fact / Status |
| :--- | :--- |
| **File Name** | `customer-churn-training.csv` (390 bytes, 13 lines including header) |
| **Row / Column Count** | 12 customer records, 7 columns (`customer_id`, `tenure_months`, `support_tickets`, `monthly_spend_inr`, `last_login_days`, `plan_type`, `churned`) |
| **Target Distribution** | `churned = 1`: 5 rows (41.67%); `churned = 0`: 7 rows (58.33%) |
| **Source & Collection Method** | **UNKNOWN.** Provided as a RabTech Academy internship starter CSV. No metadata accompanies the file describing the underlying product, collection dates, or sampling design (e.g., whether rows were artificially balanced or sampled from a specific tier). |
| **License & Usage Rights** | **UNKNOWN.** Only used here for local educational problem framing and baseline evaluation. Not licensed or sufficient for production modeling. |

### 2. Consent, Privacy & Legal Basis
- **PII Check:** Contains pseudonymous IDs (`C001`–`C012`) and aggregated behavioral/billing metrics. No names, emails, phone numbers, IP addresses, or payment credentials are present.
- **Consent Status:** **UNKNOWN.** No privacy notice, customer consent record, or retention-processing agreement (e.g., under India's Digital Personal Data Protection Act, 2023) is documented for this CSV.
- **Requirement Before Production:** Production deployment requires explicit notice/consent for automated analytics, purpose limitation (retention outreach only), and deletion/opt-out workflows keyed by `customer_id`.

### 3. Sensitive Attributes, Fairness & Proxy Risks
- **Explicit Sensitive Attributes:** None present in the 7 columns (no age, gender, caste, religion, disability, or location).
- **Proxy Risks:**
  - `plan_type` (`Basic`, `Standard`, `Pro`) and `monthly_spend_inr` (`499`–`1499` INR) strongly correlate with purchasing power / socioeconomic status. In the 12-row sample, **100% of `Basic` plan rows (5/5) are labeled `churned = 1`** and 0% of `Standard`/`Pro` rows are churned. A model trained on this would effectively discriminate against lower-spend tiers unless intervention framing is strictly supportive (help/onboarding) rather than punitive (credit/access denial).
  - `support_tickets` could penalize users experiencing accessibility barriers or language mismatches if interpreted naively as "bad customers."

### 4. Missingness & Data Quality Analysis
- **Observed Missingness:** `0` missing (`NaN`/empty) cells across all 12 rows $\times$ 7 columns.
- **Data Quality Limitations:**
  - Sample size ($N=12$) is orders of magnitude too small for statistical inference, train/test splitting, or hyperparameter tuning.
  - Perfect univariate separation across `plan_type`, `last_login_days`, and `support_tickets` strongly suggests a synthetic or heavily curated pedagogical sample rather than noisy production telemetry.
  - No observation timestamp (`snapshot_date`) or churn-event date (`churn_date`) is recorded.

### 5. Leakage Risks
1. **Temporal / Post-Outcome Leakage (`last_login_days`, `support_tickets`):** Without a fixed cutoff timestamp $T_0$, `last_login_days` (up to 30 days for `C006`) or `support_tickets` (4–5 tickets) may have been recorded **after** a customer already submitted a cancellation request (e.g., opening tickets to request a refund or stopping logins after account closure).
2. **Plan Downgrade Leakage (`plan_type`, `monthly_spend_inr`):** If a customer downgraded to `Basic` right before cancelling and only the final state was exported, the feature leaks the cancellation journey.
3. **Train/Test Leakage Risk:** With $N=12$, any global scaling/encoding before splitting — or repeated evaluation on the same 12 points — leaks all validation information.

---

## Part B: Benchmark Dataset for Tasks 3, 4 & 6 (Telco Customer Churn — OpenML `data_id=42178`)

Because `customer-churn-training.csv` ($N=12$) cannot support feature-engineering pipelines, multi-model CV tuning, or a production-style API, Tasks 3, 4, and 6 use the public **Telco Customer Churn** benchmark dataset fetched reproducibly via OpenML (`data_id=42178`).

| Dimension | Details |
| :--- | :--- |
| **Source & Citation** | IBM Sample Data Sets / Kaggle Telco Customer Churn, mirrored on OpenML (`data_id=42178`, `https://www.openml.org/d/42178`). |
| **Shape & Target** | 7,043 customer records $\times$ 20 columns (`Churn`: `No` = 5,174 [73.46%], `Yes` = 1,869 [26.54%]). |
| **Sensitive Attributes Present** | `gender` (`Male`/`Female`), `SeniorCitizen` (`0`/`1`), `Partner` (`Yes`/`No`), `Dependents` (`Yes`/`No`). **Governance rule:** In real deployments, demographic fairness parity (False Negative Rate and selection rate across `gender` and `SeniorCitizen`) must be audited before launch, or protected attributes excluded/monitored depending on legal counsel. |
| **Missingness** | Raw `TotalCharges` contains 11 blank strings (`" "`) corresponding to `tenure == 0` new subscribers; coerced to `NaN` and imputed strictly inside the training `Pipeline` (`SimpleImputer(strategy="median")`). |
| **Leakage & Provenance Caveats** | Static cross-sectional snapshot without timestamps; `TotalCharges` $\approx$ `tenure` $\times$ `MonthlyCharges`; synthetic/educational IBM sample dataset — model metrics validate the ML engineering pipeline and **must not** be claimed as live RabTech customer performance. |
