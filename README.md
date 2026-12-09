# Bias Audit of a Loan Approval Algorithm with AIF360 and SHAP

## Project Overview
This project focuses on identifying, measuring, and mitigating bias in a machine learning-based bank loan approval system. It uses a synthetic dataset of 10,000 applicants to examine gender-based discrimination and indirect bias caused by proxy features.

The project uses **Logistic Regression** for loan approval prediction, **IBM AI Fairness 360 (AIF360)** for fairness evaluation and bias mitigation, and **SHAP** for explaining individual model predictions.

## Key Features
- Synthetic loan approval dataset generation using Python.
- Gender-based bias detection.
- Fairness evaluation using Statistical Parity Difference, Disparate Impact Ratio, Equal Opportunity Difference, and Average Odds Difference.
- Bias mitigation using Reweighing (Pre-processing).
- Equalized Odds Post-processing using AIF360.
- Model explainability using SHAP.
- Proxy discrimination analysis using matched-pair applicants.

## Technologies Used
- Python
- NumPy
- Pandas
- Scikit-learn
- IBM AI Fairness 360 (AIF360)
- SHAP
- Matplotlib

## Key Findings
- Removing gender from model features does not completely eliminate bias.
- Proxy features such as industry sector can introduce indirect bias.
- Reweighing improves demographic parity.
- Equalized Odds Post-processing improves equalized odds.
- SHAP helps explain how different features influence loan approval decisions.

## Objective
To understand how machine learning bias affects automated decision-making and explore techniques to build more transparent and fair AI systems.
