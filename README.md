# Diabetes Prediction — K-Nearest Neighbors (KNN)
### Classification · Python · Scikit-learn · Medical Data

![Python](https://img.shields.io/badge/Python-3.11-blue?style=flat&logo=python)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-orange?style=flat&logo=scikit-learn)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?style=flat&logo=pandas)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=flat&logo=jupyter)
![Accuracy](https://img.shields.io/badge/Accuracy-71%25-blue?style=flat)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen?style=flat)

---

## Overview

This project applies the **K-Nearest Neighbors (KNN)** algorithm to predict whether a patient has diabetes based on medical diagnostic measurements from the Pima Indians Diabetes Dataset.

Unlike regression or logistic regression, KNN makes no assumptions about data distribution — it classifies each patient by looking at the K most similar patients in the training set. This project explores how to choose the right K, handle zero-values as missing data, and apply feature scaling to make KNN work correctly.

---

## Business / Clinical Problem

Early detection of diabetes can significantly reduce long-term complications. A model that flags high-risk patients from routine diagnostic measurements could assist clinicians in prioritising follow-up care — especially in resource-limited settings.

---

## Dataset

**File:** `diabetes.csv` — 768 patient records (Pima Indians Diabetes Dataset)

| Feature | Type | Description |
|---|---|---|
| `Pregnancies` | int | Number of times pregnant |
| `Glucose` | int | Plasma glucose concentration (2hr oral glucose test) |
| `BloodPressure` | int | Diastolic blood pressure (mm Hg) |
| `SkinThickness` | int | Triceps skinfold thickness (mm) |
| `Insulin` | int | 2-Hour serum insulin (μU/mL) |
| `BMI` | float | Body mass index (weight in kg / height in m²) |
| `DiabetesPedigreeFunction` | float | Diabetes likelihood based on family history |
| `Age` | int | Age in years |
| `Outcome` | int | **Target** — 1 = Diabetic, 0 = Non-diabetic |

**Class distribution:** ~35% diabetic (268), ~65% non-diabetic (500)

> **Note:** Zero values in `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, and `BMI` are physiologically impossible and treated as missing values. These were replaced with column means before modelling.

---

## Project Workflow

```
Data Loading → EDA → Missing Value Handling → Feature Scaling → K Optimization → Model Training → Evaluation
```

**1. Exploratory Data Analysis (EDA)**
- Pairplot to visualise feature relationships by diabetes outcome
- Heatmap of feature correlations
- Distribution analysis to identify zero-value anomalies

**2. Missing Value Treatment**
- Columns with biologically impossible zeros: `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`
- Strategy: replace zeros with column mean

**3. Feature Scaling**
- Applied `StandardScaler` — critical for KNN since it is distance-based
- Without scaling, features with larger numeric ranges (e.g. Insulin) dominate distance calculations

**4. K Optimization**
- Tested K values from 1 to 40
- Plotted test accuracy vs K to identify the elbow point
- Selected **K = 17** as the optimal value balancing bias and variance

**5. Model Training & Evaluation**
- Algorithm: `KNeighborsClassifier(n_neighbors=17)` from Scikit-learn
- Split: 70% train / 30% test
- Metrics: Confusion matrix + Classification report

---

## Results

### Final Model: K = 17

| Class | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| 0 (Non-diabetic) | 0.75 | 0.83 | 0.78 | 150 |
| 1 (Diabetic) | 0.60 | 0.48 | 0.53 | 81 |
| **Overall Accuracy** | | | **0.71** | **231** |

### Confusion Matrix (K=17)

```
              Predicted 0    Predicted 1
Actual 0         124             26
Actual 1          42             39
```

### Key Observations

- The model correctly identifies **83% of non-diabetic patients** (high recall for class 0)
- **Diabetic recall is 48%** — the model misses about half of actual diabetic cases
- This is expected with imbalanced class distribution (~65/35 split) and a relatively small dataset
- Glucose, BMI, and Age show the strongest visual separation between classes in EDA
- 71% accuracy is reasonable for KNN on this dataset without advanced class balancing techniques

---

## Tech Stack

| Tool | Purpose |
|---|---|
| Python 3.11 | Core language |
| Pandas | Data loading & manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Preprocessing, KNN, evaluation |
| Seaborn | Statistical visualisations |
| Matplotlib | K-optimization plot, confusion matrix |
| Jupyter Notebook | Development environment |

---

## How to Run

**1. Clone the repository**
```bash
git clone https://github.com/SouravDey1/diabetes-knn-classification.git
cd diabetes-knn-classification
```

**2. Install dependencies**
```bash
pip install pandas numpy scikit-learn seaborn matplotlib jupyter
```

**3. Add the dataset**

Place `diabetes.csv` in the project root folder. The dataset is available on [Kaggle](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database).

**4. Open the notebook**
```bash
jupyter notebook KNN_project.ipynb
```

---

## Repository Structure

```
diabetes-knn-classification/
│
├── KNN_project.ipynb     # Main notebook — EDA, scaling, K-tuning, evaluation
├── diabetes.csv          # Dataset (add manually)
└── README.md             # This file
```

---

## What I Learned

- Why **feature scaling is mandatory** for distance-based algorithms like KNN — skipping it produces misleading results
- How to handle **biologically impossible zero values** as missing data in medical datasets
- The **bias-variance tradeoff in K selection** — small K = overfitting, large K = underfitting
- How to use an **elbow plot** to find the optimal K value systematically
- Why **recall matters more than accuracy** in medical diagnosis — missing a diabetic patient (false negative) is more costly than a false alarm
- How **class imbalance** affects model performance and interpretation

---

## Author

**Sourav Dey**
Final-Year EEE Student · Ahsanullah University of Science and Technology (AUST)
📧 sourav41dey@gmail.com
🔗 [LinkedIn](https://www.linkedin.com/in/sourav-dey-754298251/)
🐙 [GitHub](https://github.com/SouravDey1)

---

*Part of my Data Science & Machine Learning portfolio.*

*Previous projects:*
- [Ad Click Prediction — Logistic Regression](https://github.com/SouravDey1/ad-click-logistic-regression)
- [E-Commerce Spending Prediction — Linear Regression](https://github.com/SouravDey1/ecommerce-linear-regression)
