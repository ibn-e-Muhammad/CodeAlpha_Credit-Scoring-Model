import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import warnings

warnings.filterwarnings('ignore')

train_path = 'pipeline_tabular/data/train_processed.csv'
test_path = 'pipeline_tabular/data/test_processed.csv'
readme_path = 'ReadMe.md'

# Logistic Regression baseline metrics from Phase 3 for comparison
lr_accuracy = 0.8627
lr_precision = 0.7665
lr_recall = 0.5474
lr_f1 = 0.6387

def run_phase4():
    print("Loading processed datasets...")
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    
    X_train = train_df.drop(columns=['loan_status'])
    y_train = train_df['loan_status']
    
    X_test = test_df.drop(columns=['loan_status'])
    y_test = test_df['loan_status']
    
    print("Initializing and training Random Forest model...")
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    
    print("Evaluating model...")
    y_pred = rf.predict(X_test)
    
    rf_accuracy = accuracy_score(y_test, y_pred)
    rf_precision = precision_score(y_test, y_pred)
    rf_recall = recall_score(y_test, y_pred)
    rf_f1 = f1_score(y_test, y_pred)
    rf_cm = confusion_matrix(y_test, y_pred)
    
    print(f"Accuracy: {rf_accuracy:.4f}")
    print(f"Precision: {rf_precision:.4f}")
    print(f"Recall: {rf_recall:.4f}")
    print(f"F1-Score: {rf_f1:.4f}")
    print(f"Confusion Matrix:\n{rf_cm}")
    
    # Feature Importances
    importances = rf.feature_importances_
    features = X_train.columns
    
    fi_df = pd.DataFrame({'Feature': features, 'Importance': importances})
    fi_df = fi_df.sort_values('Importance', ascending=False).head(5)
    
    top5_features_str = ""
    for idx, row in fi_df.iterrows():
        top5_features_str += f"- **{row['Feature']}**: {row['Importance']:.4f}\n"
        
    print("Top 5 Features:")
    print(top5_features_str)
    
    log_content = f"""
## Phase 4: Advanced Model Training (Random Forest)

### Hyperparameters
- **Estimators**: 100
- **Random State**: 42

### Model Comparison: Logistic Regression vs Random Forest

| Metric | Logistic Regression (Phase 3) | Random Forest (Phase 4) |
| :--- | :--- | :--- |
| **Accuracy** | {lr_accuracy:.4f} | {rf_accuracy:.4f} |
| **Precision** | {lr_precision:.4f} | {rf_precision:.4f} |
| **Recall** | {lr_recall:.4f} | {rf_recall:.4f} |
| **F1-Score** | {lr_f1:.4f} | {rf_f1:.4f} |

### Top 5 Feature Importances
{top5_features_str}

### Confusion Matrix
```text
{rf_cm}
```
"""

    print("Appending Phase 4 data to ReadMe.md...")
    with open(readme_path, 'a') as f:
        f.write(log_content)
        
    print("Phase 4 complete. Log updated.")

if __name__ == "__main__":
    run_phase4()
