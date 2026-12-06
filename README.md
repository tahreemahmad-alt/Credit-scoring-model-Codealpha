# CodeAlpha Credit Scoring Model

A machine learning project built as part of the **CodeAlpha Internship**. This project predicts an individual's financial creditworthiness and loan default risk using various classification algorithms.

---

## 🚀 Project Overview
Financial institutions need reliable ways to assess loan applicants. This model analyzes financial history (income, debts, and payment history scores) to classify whether an applicant is safe (low risk) or likely to default (high risk).

---

## 🛠️ Features & Methodology
* **Dataset Simulation:** Generates synthetic financial records including income, debts, and credit scores.
* **Feature Engineering:** Computes critical financial metrics like the **Debt-to-Income (DTI) Ratio**.
* **Data Preprocessing:** Implements `StandardScaler` for feature scaling to ensure optimal model performance.
* **Classification Models:** Trains and evaluates three distinct machine learning algorithms:
  1. Logistic Regression
  2. Decision Tree Classifier
  3. Random Forest Classifier
* **Evaluation Metrics:** Assesses models using Precision, Recall, F1-Score, and ROC-AUC scores.

---

## 📂 Project Structure
```text
├── creditscoringmodel.py   # Main Python script containing the complete pipeline
├── README.md               # Project documentation