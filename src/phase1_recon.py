import pandas as pd
import os

# Define paths
data_path = 'pipeline_tabular/data/credit_risk_dataset/credit_risk_dataset.csv'
readme_path = 'ReadMe.md'

def run_reconnaissance():
    print("Loading dataset...")
    df = pd.read_csv(data_path)
    
    shape = df.shape
    columns = df.columns.tolist()
    dtypes = df.dtypes
    missing_values = df.isnull().sum()
    
    log_content = f"""
## Phase 1: Planning, Setup & Data Reconnaissance

### Initial Data Reconnaissance
- **Data Shape (Rows, Columns)**: {shape}
- **Columns**: {', '.join(columns)}

#### Data Types:
"""
    for col in columns:
        log_content += f"- `{col}`: {dtypes[col]}\n"
        
    log_content += "\n#### Exact Counts of Missing Values:\n"
    for col in columns:
        if missing_values[col] > 0:
            log_content += f"- `{col}`: {missing_values[col]} missing values\n"
        else:
            log_content += f"- `{col}`: No missing values\n"

    print("Appending reconnaissance data to ReadMe.md...")
    with open(readme_path, 'a') as f:
        f.write(log_content)
        
    print("Phase 1 complete. Log updated.")

if __name__ == "__main__":
    run_reconnaissance()
