# Predicting Irrigation Need - Kaggle Playground Series S6E4

A machine learning classification project built for the Kaggle Playground Series Season 6 Episode 4 competition, focused on predicting irrigation demand levels (`Low`, `Medium`, `High`) using agricultural, environmental, and crop-related features.

---

## Competition Overview

The objective of this competition is to accurately classify irrigation need based on factors such as:

- Soil properties
- Moisture levels
- Weather conditions
- Crop type and growth stage
- Irrigation history
- Water source and farming region

This project uses multiclass classification techniques with special attention to **class imbalance**, as the `High` irrigation need category is significantly underrepresented.

---

## Dataset Information

- **Training Rows:** 630,000
- **Testing Rows:** 270,000
- **Features:** 19 input variables after removing `id`
- **Target:** `Irrigation_Need`

### Target Classes:
- Low
- Medium
- High

---

## Exploratory Findings

Initial data reconnaissance revealed:

- No missing values across train and test sets
- A mix of numerical and categorical agricultural features
- Strong predictive separation in:
  - `Soil_Moisture`
  - `Rainfall_mm`
  - `Temperature_C`
- Significant target imbalance:
  - `Low` dominant
  - `Medium` moderate
  - `High` minority class

Because the competition metric is **Balanced Accuracy**, handling the minority class was critical.

---

## Preprocessing Pipeline

- Removed non-informative `id` column
- Converted numeric fields to proper numerical dtype
- Applied one-hot encoding to categorical features using combined train + test processing
- Label encoded target variable
- Generated class-balanced sample weights for minority-sensitive training

---

## Models Evaluated

### 1. Weighted XGBoost Classifier
Used as the first strong multiclass baseline with stratified cross-validation.

**Balanced Accuracy:** `0.9691`

---

### 2. Weighted CatBoost Classifier
CatBoost slightly outperformed XGBoost due to its handling of mixed feature interactions.

**Balanced Accuracy:** `0.9692`

---

### 3. XGBoost + CatBoost Probability Ensemble
A soft voting ensemble was tested, but model diversity was insufficient and performance slightly decreased.

**Balanced Accuracy:** `0.9687`

---

## Final Selected Model

### Weighted CatBoost Classifier

Chosen because it delivered the best validation performance while maintaining stable multiclass minority prediction behavior.

---

## Kaggle Public Leaderboard Score

**Public Score:** `0.96471`

This score places the solution in a competitive and respectable range for a first-pass multiclass imbalanced classification build.

---

## Key Learning Outcomes

This project focused heavily on:

- Multiclass classification workflow
- Balanced Accuracy evaluation
- Class imbalance handling
- Sample weighting strategies
- Gradient boosting model comparison
- Ensemble validation and rejection based on metric evidence

---

## Tech Stack

- Python
- Pandas
- NumPy
- Matplotlib / Seaborn
- Scikit-learn
- XGBoost
- CatBoost

---

## Repository Structure

```bash
Kaggle_Irrigation/
│── train.csv
│── test.csv
│── sample_submission.csv
│── irrigation_prediction.ipynb
│── submission.csv
│── README.md