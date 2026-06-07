### 🚀 Project Overview

A robust Machine Learning Classification Pipeline predicting an individual's creditworthiness and loan default risk based on historical financial metrics. The pipeline utilizes a highly optimized Random Forest classifier serialized from a stringent engineering workflow, featuring a Streamlit frontend for real-time live inference.

### 📦 Installation & Environment Setup

1. **Clone the repository:**
   ```bash
   git clone <repository_url>
   cd CodeAlpha_Credit-Scoring-Model
   ```
2. **Create a virtual environment (optional but recommended):**
   ```bash
   python -m venv venv
   # On Windows:
   .\venv\Scripts\activate
   # On Mac/Linux:
   source venv/bin/activate
   ```
3. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

### 📊 Dataset Procurement

The pipeline relies on the Credit Risk Dataset. Acquire the dataset from "https://www.kaggle.com/datasets/laotse/credit-risk-dataset" and place it exactly at this path to prevent ingestion breaks:
`pipeline_tabular/data/credit_risk_dataset/credit_risk_dataset.csv`

### ⚙️ Execution & Inference Pipeline Order

To safely recreate the models and processing environment from scratch, execute the scripts sequentially:

1. `python src/phase1_recon.py` - Setup & Data Reconnaissance
2. `python src/phase2_preprocessing.py` - The "Swiss Army" Data Preprocessing Pipeline
3. `python src/phase3_baseline.py` - Baseline Model Training (Logistic Regression)
4. `python src/phase4_advanced.py` - Advanced Model Training (Random Forest)
5. `python src/phase5_finalization.py` - Comparative Evaluation & Serialization
6. `streamlit run src/app.py` - Launch the live Web UI

---

# Credit Scoring Model Pipeline

This file serves as the complete, ongoing project report and development log.

**CRITICAL RULE APPLIED**: APPEND-ONLY log. Old data remains intact, new data is appended chronologically.

## Phase 1: Planning, Setup & Data Reconnaissance

### Initial Data Reconnaissance

- **Data Shape (Rows, Columns)**: (32581, 12)
- **Columns**: person_age, person_income, person_home_ownership, person_emp_length, loan_intent, loan_grade, loan_amnt, loan_int_rate, loan_status, loan_percent_income, cb_person_default_on_file, cb_person_cred_hist_length

#### Data Types:

- `person_age`: int64
- `person_income`: int64
- `person_home_ownership`: object
- `person_emp_length`: float64
- `loan_intent`: object
- `loan_grade`: object
- `loan_amnt`: int64
- `loan_int_rate`: float64
- `loan_status`: int64
- `loan_percent_income`: float64
- `cb_person_default_on_file`: object
- `cb_person_cred_hist_length`: int64

#### Exact Counts of Missing Values:

- `person_age`: No missing values
- `person_income`: No missing values
- `person_home_ownership`: No missing values
- `person_emp_length`: 895 missing values
- `loan_intent`: No missing values
- `loan_grade`: No missing values
- `loan_amnt`: No missing values
- `loan_int_rate`: 3116 missing values
- `loan_status`: No missing values
- `loan_percent_income`: No missing values
- `cb_person_default_on_file`: No missing values
- `cb_person_cred_hist_length`: No missing values

## Phase 2: The "Swiss Army" Data Preprocessing Pipeline

### 1. Handling Missing Values

- **`person_emp_length` median used for imputation**: 4.0
- **`loan_int_rate` median used for imputation**: 10.99
- **Remaining missing values in both columns**: 0

### 2. Train-Test Split (Preventing Data Leakage)

- **Target variable**: `loan_status`
- **Train/Test Split**: 80% / 20%
- **Random State**: 42

### 3. Categorical String Encoding

- **Columns Encoded**: `person_home_ownership`, `loan_intent`, `loan_grade`, `cb_person_default_on_file`
- **Method**: One-Hot Encoding (pd.get_dummies, drop_first=True)
- **Shape of `X_train` post-encoding**: (26064, 22)
- **Shape of `X_test` post-encoding**: (6517, 22)

### 4. Feature Scaling

- **Method**: StandardScaler applied to continuous numerical features (fit strictly on `X_train`, transformed on both).
- **Parameters for top 3 numerical features**:
  - `person_age`: Mean = 27.7647, Variance = 40.8625
  - `person_income`: Mean = 66171.8438, Variance = 4044719901.2664
  - `person_emp_length`: Mean = 4.7656, Variance = 16.4373

### 5. Verification Output

- **Final shape of `X_train`**: (26064, 22)
- **Final shape of `X_test`**: (6517, 22)
- **Final shape of `y_train`**: (26064,)
- **Final shape of `y_test`**: (6517,)

## Phase 3: Baseline Model Training (Logistic Regression)

### Hyperparameters

- **Solver**: `lbfgs`
- **Max Iterations**: `1000`
- **Random State**: `42`

### Evaluation Metrics

| Metric        | Score  |
| :------------ | :----- |
| **Accuracy**  | 0.8627 |
| **Precision** | 0.7665 |
| **Recall**    | 0.5474 |
| **F1-Score**  | 0.6387 |

### Confusion Matrix

```text
[[4831  241]
 [ 654  791]]
```

## Phase 4: Advanced Model Training (Random Forest)

### Hyperparameters

- **Estimators**: 100
- **Random State**: 42

### Model Comparison: Logistic Regression vs Random Forest

| Metric        | Logistic Regression (Phase 3) | Random Forest (Phase 4) |
| :------------ | :---------------------------- | :---------------------- |
| **Accuracy**  | 0.8627                        | 0.9291                  |
| **Precision** | 0.7665                        | 0.9432                  |
| **Recall**    | 0.5474                        | 0.7239                  |
| **F1-Score**  | 0.6387                        | 0.8191                  |

### Top 5 Feature Importances

- **loan_percent_income**: 0.2221
- **person_income**: 0.1498
- **loan_int_rate**: 0.1218
- **loan_amnt**: 0.0801
- **person_home_ownership_RENT**: 0.0785

### Confusion Matrix

```text
[[5009   63]
 [ 399 1046]]
```

## Phase 5: Comparative Evaluation & Finalization

### Technical Conclusion

The Random Forest model has definitively outperformed the Baseline Logistic Regression model across every key performance indicator. Most notably, the **Recall score experienced a substantial jump from 54.7% to 72.4%**.

**Why did this happen?**
Logistic Regression relies on finding linear decision boundaries, which limits its predictive capability when dealing with complex, interacting financial variables. The Random Forest ensemble technique natively captures **non-linear relationships** and conditional feature interactions. As demonstrated by our Feature Importances in Phase 4, the primary drivers of loan default risk involve heavy ratio thresholds�such as `loan_percent_income` and `person_income`. Decision trees are exceptionally adept at learning sequential step-function rules on these continuous variables (e.g., if income < $40k AND loan_percent_income > 20%, then default risk is high), whereas linear models struggle without explicit and manual polynomial feature engineering. This structural capacity to capture complex interactions allowed the Random Forest to correctly identify far more actual defaults, hence the massive lift in Recall.

### Model Serialization

The final, optimized RandomForestClassifier artifact has been serialized using `joblib` and securely exported for downstream UI or production ingestion.

- **Artifact Path:** `models/credit_risk_rf_model.pkl`

**Status Declaration:**
**Pipeline A - Credit Scoring Model** is officially locked, completed, and production-ready.

## Phase 6: Streamlit Frontend Deployment

### Frontend Implementation

- **UI Script Location**: `src/app.py`
- **Interface**: A highly professional, clean financial dashboard styling utilizing Streamlit responsive columns to elegantly collect all 6 numerical and 4 categorical data metrics.
- **Model Integration**: The frontend utilizes Streamlit's `@st.cache_resource` decorator to securely load the Random Forest artifact (`models/credit_risk_rf_model.pkl`). Crucially, to guarantee absolute **Feature Invariance Alignment**, the app reconstructs the strict training environment (StandardScaler matrices + `pd.get_dummies` column alignment limits) entirely in-memory at startup. This securely prevents any dimensionality mismatch errors on live user inputs.
- **UX Evaluation Engine**: Leveraging both `.predict()` and `.predict_proba()`, dynamic UI response cards visually articulate decisions: Green denoting "Loan Approved (Low Risk)" and Red indicating "Loan Denied (High Risk)", bolstered by explicit percentage precision confidence scoring.
