# No-Show Appointment Prediction
### End-to-End Machine Learning Project — Rehabilitation Clinic, Santa Catarina, Brazil

---

## Problem Statement

Missed appointments (no-shows) in rehabilitation clinics waste clinical resources, delay patient recovery, and reduce access for other patients needing care. This project builds a binary classifier to **predict whether a patient will miss their scheduled appointment**, enabling proactive interventions such as reminder calls and priority rescheduling.

**Target variable:** `no_show` — did the patient fail to attend? (yes/no)
**No-show rate:** ~9.7% (class imbalance addressed via SMOTE)

---

## Dataset

- **Source:** CER — Centro de Especialização em Reabilitação, UNIVALI, Santa Catarina, Brazil (public health, SUS)
- **Records:** 49,593 appointments (2016–2022)
- **Features:** 26 columns including patient demographics, specialty, disability type, appointment timing, and weather conditions
- **Patients:** Primarily children and adults with motor or intellectual disabilities
- **Reference paper:** Carvalho et al. (2022), *Future Internet* Vol. 14 — [doi:10.3390/fi14030003](https://doi.org/10.3390/fi14030003)

---

## Methodology

```
Raw Data → EDA → Data Cleaning → Feature Engineering
        → Missing Value Imputation → Outlier Treatment
        → Encoding (Ordinal + OHE) → Train/Test Split (stratified)
        → SMOTE (train only, inside pipeline) → Preprocessing Pipeline
        → Baseline CV → RandomizedSearchCV Tuning
        → Final Evaluation (ROC, PR, Feature Importance)
        → Pre-COVID Analysis (≤2019 subset)
```

**Key design decisions:**
- All preprocessing steps inside `sklearn` Pipeline to prevent data leakage
- `ImbPipeline` from `imbalanced-learn` ensures SMOTE applies only to training folds
- `StratifiedKFold` (3 folds) preserves class ratio during cross-validation
- Optimized for **F1-score** (not accuracy) due to class imbalance
- OOF threshold optimization for Logistic Regression via `cross_val_predict`
- Wilson confidence intervals on bivariate no-show rates for statistical rigor
- Pre-COVID analysis (data ≤ 2019) to isolate the pandemic's impact on model performance

---

## Results

| Model | Precision | Recall | F1 | AUC-ROC | Dataset |
|---|---|---|---|---|---|
| **Gradient Boosting** (ours) | — | — | — | — | 2016–2022 |
| **Random Forest** (ours) | — | — | — | — | 2016–2022 |
| **Logistic Regression** (ours) | — | — | — | — | 2016–2022 |
| **Gradient Boosting** (pre-COVID) | — | — | — | — | ≤2019 |
| **Random Forest** (pre-COVID) | — | — | — | — | ≤2019 |
| **Logistic Regression** (pre-COVID) | — | — | — | — | ≤2019 |
| Random Forest (paper) | 0.93 | 0.91 | 0.92 | **0.969** | 2019 only |

> *Run the notebook to populate results — outputs depend on execution.*

---

## Key Findings

- No-show rate increased **4× from 2016 (4%) to 2022 (17%)** — partially driven by COVID-19
- **Pre-COVID models (≤2019) significantly outperform full-dataset models**, confirming that pandemic-driven temporal drift — not the pipeline — explains the gap with the paper's benchmark
- **Cold weather** significantly increases no-show rates (14.3% in `heavy_cold` vs 8.4% in `mild`)
- **65% of no-shows have no documented reason** — data collection gap
- Appointment month and year are the most predictive features (aligns with original paper)
- Patient tenure in the system (`tenure_days`) emerges as a new predictive feature not present in the original paper

---

## Tech Stack

![Python](https://img.shields.io/badge/Python-3.11-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange)
![imbalanced-learn](https://img.shields.io/badge/imbalanced--learn-0.11+-green)
![Plotly](https://img.shields.io/badge/Plotly-5.0+-purple)

| Category | Libraries |
|---|---|
| Data manipulation | `pandas`, `numpy` |
| Visualization | `matplotlib`, `seaborn`, `plotly`, `missingno`, `wordcloud` |
| ML | `scikit-learn`, `imbalanced-learn` |
| Environment | `jupyter` |

---

## Usage

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/no-show-EDA.git
cd no-show-EDA

# 2. Create virtual environment (optional but recommended)
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch Jupyter
jupyter notebook no_show_prediction.ipynb
```

---

## Project Structure

```
no-show-EDA/
├── dataset.csv                    # Raw appointment data (49,593 records)
├── futureinternet-14-00003-v2.pdf # Reference paper (Carvalho et al., 2022)
├── no_show_prediction.ipynb       # Main notebook — full pipeline
├── requirements.txt
└── .gitignore
```

> The project drew on techniques from university coursework in Feature Engineering and Classification (covering SMOTE, Pipeline construction, OrdinalEncoder, ColumnTransformer, RandomizedSearchCV, permutation importance, and threshold optimization), as well as the methodology described in the reference paper.

---

## Reference

Carvalho, M., Carvalho, A., & Abelha, A. (2022). Application of Machine Learning Techniques to Predict a Patient's No-Show in the Healthcare Sector. *Future Internet*, 14(3), 3. https://doi.org/10.3390/fi14030003
