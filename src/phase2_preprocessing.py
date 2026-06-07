import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import warnings

warnings.filterwarnings('ignore')

# Define paths
data_path = 'pipeline_tabular/data/credit_risk_dataset/credit_risk_dataset.csv'
readme_path = 'ReadMe.md'

def run_phase2():
    print("Loading dataset...")
    df = pd.read_csv(data_path)
    
    # 1. Handling Missing Values
    emp_length_median = df['person_emp_length'].median()
    int_rate_median = df['loan_int_rate'].median()
    
    df['person_emp_length'] = df['person_emp_length'].fillna(emp_length_median)
    df['loan_int_rate'] = df['loan_int_rate'].fillna(int_rate_median)
    
    missing_count = df[['person_emp_length', 'loan_int_rate']].isnull().sum().sum()
    print(f"Missing count after imputation: {missing_count}")
    
    # 2. Train-Test Split
    X = df.drop(columns=['loan_status'])
    y = df['loan_status']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)
    
    # 3. Categorical String Encoding
    categorical_cols = ['person_home_ownership', 'loan_intent', 'loan_grade', 'cb_person_default_on_file']
    
    # One-Hot Encoding using pd.get_dummies
    X_train_encoded = pd.get_dummies(X_train, columns=categorical_cols, drop_first=True)
    X_test_encoded = pd.get_dummies(X_test, columns=categorical_cols, drop_first=True)
    
    # Align the columns to ensure both train and test have the same dummy columns 
    # (prevents data leakage / shape mismatches if a category is missing in test)
    X_train_encoded, X_test_encoded = X_train_encoded.align(X_test_encoded, join='left', axis=1, fill_value=0)
    
    shape_post_encode_train = X_train_encoded.shape
    shape_post_encode_test = X_test_encoded.shape
    
    # 4. Feature Scaling
    # Select continuous numerical columns
    num_cols = X_train.select_dtypes(include=['int64', 'float64']).columns.tolist()
    
    scaler = StandardScaler()
    
    # Fit strictly on training, transform on both
    X_train_encoded[num_cols] = scaler.fit_transform(X_train_encoded[num_cols])
    X_test_encoded[num_cols] = scaler.transform(X_test_encoded[num_cols])
    
    scaler_mean = scaler.mean_
    scaler_var = scaler.var_
    
    top3_features = num_cols[:3]
    top3_means = scaler_mean[:3]
    top3_vars = scaler_var[:3]
    
    final_shape_X_train = X_train_encoded.shape
    final_shape_X_test = X_test_encoded.shape
    final_shape_y_train = y_train.shape
    final_shape_y_test = y_test.shape
    
    # Construct log content
    log_content = f"""
## Phase 2: The "Swiss Army" Data Preprocessing Pipeline

### 1. Handling Missing Values
- **`person_emp_length` median used for imputation**: {emp_length_median}
- **`loan_int_rate` median used for imputation**: {int_rate_median}
- **Remaining missing values in both columns**: {missing_count}

### 2. Train-Test Split (Preventing Data Leakage)
- **Target variable**: `loan_status`
- **Train/Test Split**: 80% / 20%
- **Random State**: 42

### 3. Categorical String Encoding
- **Columns Encoded**: `person_home_ownership`, `loan_intent`, `loan_grade`, `cb_person_default_on_file`
- **Method**: One-Hot Encoding (pd.get_dummies, drop_first=True)
- **Shape of `X_train` post-encoding**: {shape_post_encode_train}
- **Shape of `X_test` post-encoding**: {shape_post_encode_test}

### 4. Feature Scaling
- **Method**: StandardScaler applied to continuous numerical features (fit strictly on `X_train`, transformed on both).
- **Parameters for top 3 numerical features**:
  - `{top3_features[0]}`: Mean = {top3_means[0]:.4f}, Variance = {top3_vars[0]:.4f}
  - `{top3_features[1]}`: Mean = {top3_means[1]:.4f}, Variance = {top3_vars[1]:.4f}
  - `{top3_features[2]}`: Mean = {top3_means[2]:.4f}, Variance = {top3_vars[2]:.4f}

### 5. Verification Output
- **Final shape of `X_train`**: {final_shape_X_train}
- **Final shape of `X_test`**: {final_shape_X_test}
- **Final shape of `y_train`**: {final_shape_y_train}
- **Final shape of `y_test`**: {final_shape_y_test}
"""

    print("Appending Phase 2 data to ReadMe.md...")
    with open(readme_path, 'a') as f:
        f.write(log_content)
        
    # Save the processed datasets for Phase 3 to load cleanly
    print("Saving processed datasets to pipeline_tabular/data/")
    X_train_encoded['loan_status'] = y_train
    X_test_encoded['loan_status'] = y_test
    X_train_encoded.to_csv('pipeline_tabular/data/train_processed.csv', index=False)
    X_test_encoded.to_csv('pipeline_tabular/data/test_processed.csv', index=False)
        
    print("Phase 2 complete. Log updated.")

if __name__ == "__main__":
    run_phase2()
