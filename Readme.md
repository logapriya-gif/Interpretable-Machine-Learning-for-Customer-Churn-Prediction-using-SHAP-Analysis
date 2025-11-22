# Advanced Customer Churn Prediction Using XGBoost, SHAP & Explainable AI

## Project Overview

This project builds an advanced and fully explainable machine learning pipeline for telecom customer churn prediction. It includes complete data preprocessing, rich feature engineering, XGBoost modeling with hyperparameter tuning, SHAP-based interpretability, and actionable business insights. Designed for academic submissions, job-readiness projects, and real-world analytics.

---

## 1. Data Cleaning & Preprocessing

- Standardized column names
- Converted numeric-like features to numeric
- Mapped churn labels to binary
- Handled missing values using median imputation
- Encoded categorical variables using LabelEncoder
- Ensured dataset consistency for modeling

---

## 2. Advanced Feature Engineering

To significantly improve model performance, several useful features were engineered:

- **Tenure buckets** (0–6, 6–12, 12–24, 24–48, 48+)
- **mon_x_tenure** → Interaction between monthly charges and tenure
- **num_services** → Total services subscribed by the customer
- **payment_risk** → Identifies customers using risk‑prone payment methods
- **multiplelines flag** → Encodes multiple line usage
- Automatic missing value handling & label encoding

These features help the model understand customer value, engagement, loyalty, and risk patterns.

---

## 3. Model Training with Hyperparameter Tuning

The model uses **XGBoost**, optimized via **RandomizedSearchCV**:

- 40 iterations
- 3‑fold cross‑validation
- Optimized for **F1-score**
- Best model saved as `xgb_best_model.joblib`

This ensures a highly accurate and well‑regularized churn prediction model.

---

## 4. Model Evaluation

Metrics used:

- **Accuracy**
- **F1 Score**
- **ROC–AUC Score**
- **Classification Report**
- **Confusion Matrix Heatmap**

These metrics validate the model’s robustness, especially on imbalanced churn data.

---

## 5. Explainable AI (SHAP)

### **Global SHAP**

Shows the most important drivers behind churn:

- Tenure
- Charges
- Service count
- Payment behavior
- Contract type

### **Local SHAP**

Generated for:

- Highest‑risk customer
- Lowest‑risk customer
- Random customer

Each includes:

- SHAP force plot
- Top 5 feature contributions
- Human-readable reasoning

This provides transparency needed for business adoption.

---

## 6. Business Recommendations

1. Short‑tenure customers with high charges should receive retention offers.
2. Encourage high‑risk payment method users to shift to stable billing modes.
3. Provide bundle upgrade offers to low‑engagement (few services) customers.
4. Use SHAP insights to route high‑risk customers to retention workflows.
5. Retrain the model quarterly to adapt to shifting customer behavior.

---

## Output Files

- `churn_predictions_improved.ipynb`
- `churn_predictions_output_improved.csv`
- `xgb_best_model.joblib`
- SHAP visualizations

---

## How to Run

```bash
pip install -r requirements.txt
```

Open the notebook:

```bash
jupyter notebook churn_predictions_improved.ipynb
```

Update dataset path if needed and run all cells.

---

## Summary

This project delivers a powerful, explainable, and business-focused churn prediction system. It blends strong ML techniques with practical interpretability, making it ideal for both academic evaluation and real-world deployment.
