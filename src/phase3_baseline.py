import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import warnings

warnings.filterwarnings('ignore')

train_path = 'pipeline_tabular/data/train_processed.csv'
test_path = 'pipeline_tabular/data/test_processed.csv'
readme_path = 'ReadMe.md'

def run_phase3():
    print("Loading processed datasets...")
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    
    X_train = train_df.drop(columns=['loan_status'])
    y_train = train_df['loan_status']
    
    X_test = test_df.drop(columns=['loan_status'])
    y_test = test_df['loan_status']
    
    print("Initializing and training Logistic Regression baseline model...")
    hyperparams = {'random_state': 42, 'max_iter': 1000, 'solver': 'lbfgs'}
    model = LogisticRegression(**hyperparams)
    
    model.fit(X_train, y_train)
    
    print("Evaluating model...")
    y_pred = model.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-Score: {f1:.4f}")
    print(f"Confusion Matrix:\n{cm}")
    
    log_content = f"""
## Phase 3: Baseline Model Training (Logistic Regression)

### Hyperparameters
- **Solver**: `{hyperparams['solver']}`
- **Max Iterations**: `{hyperparams['max_iter']}`
- **Random State**: `{hyperparams['random_state']}`

### Evaluation Metrics

| Metric | Score |
| :--- | :--- |
| **Accuracy** | {accuracy:.4f} |
| **Precision** | {precision:.4f} |
| **Recall** | {recall:.4f} |
| **F1-Score** | {f1:.4f} |

### Confusion Matrix
```text
{cm}
```
"""

    print("Appending Phase 3 data to ReadMe.md...")
    with open(readme_path, 'a') as f:
        f.write(log_content)
        
    print("Phase 3 complete. Log updated.")

if __name__ == "__main__":
    run_phase3()
