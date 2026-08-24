# 🚪 Telco Customer Churn Prediction & Model Explainability (SHAP)

An end-to-end classification pipeline built with **XGBoost**, **SMOTE**, and **SHAP** to predict customer attrition and interpret key operational drivers behind churn.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![XGBoost](https://img.shields.io/badge/Model-XGBoost-orange)
![SHAP](https://img.shields.io/badge/Interpretability-SHAP-brightgreen)

---

## 📌 Business Problem & Impact

Customer acquisition costs significantly exceed retention costs. The goal of this project is to identify customers at high risk of canceling service prior to contract expiration, enabling proactive targeted retention offers.

### Key Results
* **ROC-AUC Score:** `0.8418`
* **Class Balancing:** Balanced target distribution from initial imbalance using **SMOTE** (Synthetic Minority Over-sampling Technique).
* **Recall Priority:** Model tuned to maximize recall on churned class to minimize costly false negatives.

---

## 🛠️ Pipeline Architecture

1. **Preprocessing & Encoding:** Cleaned numerical variables and encoded high-cardinality categorical features using `ColumnTransformer` (`StandardScaler` + `OneHotEncoder`).
2. **Resampling:** Applied SMOTE to training sets only to eliminate target imbalance without data leakage.
3. **Model Selection:** Trained Gradient Boosted Decision Trees (`XGBClassifier`) tuned for recall optimization.
4. **Explainable AI (XAI):** Computed TreeSHAP additive feature explanations to reveal global and local feature impacts.

---

## 📊 Key Business Insights

* **Contract Structure:** Month-to-month contracts represent the highest single predictor of customer churn.
* **Service Vulnerabilities:** Customers subscribed to Fiber Optic internet without secondary add-ons (like `OnlineSecurity` or `TechSupport`) exhibit elevated churn rates.
* **Payment Channels:** Electronic Check payment method correlates positively with higher customer turnover.

---

## 🚀 Live Demo

Access the interactive web app here: **[Telco Churn Risk Predictor App](https://telco-churn-prediction-42akhmskwqym79cgzwtwph.streamlit.app/)**

---

## 💻 Environment Setup

```bash
git clone [https://github.com/Oatile-beep/telco-churn-prediction.git](https://github.com/Oatile-beep/telco-churn-prediction.git)
cd telco-churn-prediction
pip install -r requirements.txt
