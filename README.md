# ai4i-2020-predictive-maintenance
Industrial Predictive Maintenance using ML &amp; SHAP (AI4I 2020 Dataset) — IIT Roorkee / CloudxLab Capstone
# Industrial Predictive Maintenance Using Machine Learning & SHAP

**Capstone Project** — Post Graduate Certification in AI & Data Science (E&ICT Academy, IIT Roorkee / CloudxLab)  
**Author:** Aneesha Mishra

---

## Project Overview

Unplanned industrial machine failures cause costly downtime and safety risks, yet failures are rare (**3.39%** of operating cycles). Standard accuracy is misleading on imbalanced datasets (a naive model predicting "Normal" every time still achieves **96.6% accuracy**).

This project builds a leakage-free, interpretable machine learning pipeline on the **AI4I 2020 Predictive Maintenance Dataset** to predict machine failures strictly from live sensor telemetry, evaluate performance with imbalance-aware metrics (**PR-AUC, Recall, Precision, F1-Score**), and explain predictions using **SHAP**.

---

## Dataset

* **Source:** [AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) (Matzka, 2020)
* **Size:** 10,000 operating cycles, 14 columns, 0 missing values
* **Class Distribution:** 9,661 Normal (`0`) vs. 339 Failures (`1` — **3.39%**)

---

## Methodology

1. **Data Leakage Prevention:** Dropped identifier columns (`UDI`, `Product ID`) and all 5 failure-mode indicator columns (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) so models rely strictly on live sensor readings.
2. **Physics-Based Feature Engineering:**
   * `Temp_diff_K = Process_temp_K - Air_temp_K` *(captures heat dissipation)*
   * `Power_W = Torque_Nm * (Rotational_speed_rpm * 2π / 60)` *(captures mechanical load)*
   * One-hot encoded product quality (`Type`: `L`, `M`, `H`).
3. **Validation Strategy:** Stratified 80/20 train/test split (2,000 test samples, 68 failures).
4. **Imbalance-Aware Modeling:**
   * **Logistic Regression (Baseline):** `StandardScaler` inside a `Pipeline` + `class_weight="balanced"`
   * **Random Forest:** 200 trees + `class_weight="balanced"`
   * **XGBoost:** 200 estimators, `max_depth=5`, `learning_rate=0.05`, `scale_pos_weight` (~28.5)
5. **Explainability:** TreeSHAP summary analysis on XGBoost to verify physical failure drivers.

---

## Model Comparison (Test Set — 2,000 Samples, 68 Failures)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (Baseline) | 0.8590 | 0.1777 | 0.8676 | 0.2950 | 0.9339 | 0.4657 |
| **Random Forest** | **0.9890** | **0.9423** | 0.7206 | **0.8167** | 0.9733 | **0.8601** |
| **XGBoost** | 0.9780 | 0.6333 | **0.8382** | 0.7215 | **0.9765** | 0.8560 |

* **Non-Linear Gains:** Tree ensembles nearly doubled the linear baseline's PR-AUC (**~0.86 vs. 0.47**).
* **Operational Trade-off:** **Random Forest** maximizes Precision (**94.2%**) and F1 (**0.817**) when false alarms are costly; **XGBoost** maximizes Recall (**83.8%**, catching **57 of 68** failures) and ROC-AUC (**0.977**) when missed failures are costly.

---

## Key Inferences (SHAP Explainability)

![SHAP Feature Impact](images_predicitive_maintenance/06_shap_summary.png)

* **Engineered Features Validated:** Both physics-based features—`Power_W` (#3) and `Temp_diff_K` (#5)—ranked in the top 5 predictors alongside `Tool_wear_min`, `Rotational_speed_rpm`, and `Torque_Nm`.
* **Physical Failure Drivers:** High tool wear, high torque, low rotational speed, and narrow temperature differentials sharply increase failure risk—aligning with real-world wear, overstrain, and overheating mechanics.

---

## Repository Structure

* `AI4I_2020_Predictive_Maintenance.ipynb` — Complete EDA, modeling & SHAP notebook
* `images/` — High-resolution charts (300 DPI):
  * `01_class_imbalance.png`
  * `02_sensor_distributions.png`
  * `03_correlation_heatmap.png`
  * `04_roc_pr_curves.png`
  * `05_confusion_matrix_xgb.png`
  * `06_shap_summary.png`
* `README.md` — Project documentation

---

## Limitations & Future Work

* **Synthetic Benchmark:** AI4I 2020 is synthetically generated with zero missing values; factory deployment requires validation and drift monitoring on live sensor telemetry.
* **Cost-Sensitive Threshold Tuning:** Calibrating probabilities and tuning the decision threshold around actual downtime vs. inspection costs.
* **Multi-Class Failure Diagnosis:** Extending the pipeline to predict specific failure modes (`TWF`, `HDF`, `PWF`, `OSF`) so maintenance teams know *what* to repair, not just *when*.

---

## Tech Stack

`Python` · `Google Colab` · `Pandas` · `NumPy` · `Scikit-learn` · `XGBoost` · `SHAP` · `Matplotlib` · `Seaborn`
