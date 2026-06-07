import streamlit as st
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Credit Risk Analyzer", page_icon="🏦", layout="centered")

@st.cache_resource
def load_model_and_preprocessors():
    # Load optimal serialized RF Model
    model = joblib.load('models/credit_risk_rf_model.pkl')
    
    # Rebuild scaler and dummy column geometry from raw data 
    # to maintain feature invariance and 1:1 training parity on inputs.
    raw_df = pd.read_csv('pipeline_tabular/data/credit_risk_dataset/credit_risk_dataset.csv')
    
    emp_length_median = raw_df['person_emp_length'].median()
    int_rate_median = raw_df['loan_int_rate'].median()
    
    raw_df['person_emp_length'] = raw_df['person_emp_length'].fillna(emp_length_median)
    raw_df['loan_int_rate'] = raw_df['loan_int_rate'].fillna(int_rate_median)
    
    X = raw_df.drop(columns=['loan_status'])
    y = raw_df['loan_status']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)
    
    categorical_cols = ['person_home_ownership', 'loan_intent', 'loan_grade', 'cb_person_default_on_file']
    X_train_encoded = pd.get_dummies(X_train, columns=categorical_cols, drop_first=True)
    
    num_cols = X_train.select_dtypes(include=['int64', 'float64']).columns.tolist()
    scaler = StandardScaler()
    scaler.fit(X_train_encoded[num_cols])
    
    model_columns = X_train_encoded.columns
    
    return model, scaler, num_cols, categorical_cols, model_columns

model, scaler, num_cols, categorical_cols, model_columns = load_model_and_preprocessors()

# UI Layout
st.title("🏦 Credit Risk Analyzer")
st.markdown("Enter the applicant's financial details below to execute real-time credit default risk inference utilizing the optimized Random Forest ensemble.")

st.header("Applicant Profile")
col1, col2 = st.columns(2)

with col1:
    person_age = st.number_input("Age", min_value=18, max_value=120, value=25)
    person_income = st.number_input("Annual Income ($)", min_value=0, value=50000, step=1000)
    person_emp_length = st.number_input("Employment Length (Years)", min_value=0.0, value=2.0, step=0.5)
    
with col2:
    loan_amnt = st.number_input("Loan Amount ($)", min_value=500, value=10000, step=500)
    loan_int_rate = st.number_input("Interest Rate (%)", min_value=0.0, max_value=40.0, value=10.0, step=0.1)
    cb_person_cred_hist_length = st.number_input("Credit History Length (Years)", min_value=0, max_value=60, value=3)

# Derive loan_percent_income dynamically exactly as the model expects
loan_percent_income = loan_amnt / person_income if person_income > 0 else 0.0

st.header("Categorical Indicators")
col3, col4 = st.columns(2)

with col3:
    person_home_ownership = st.selectbox("Home Ownership", ["RENT", "OWN", "MORTGAGE", "OTHER"])
    loan_intent = st.selectbox("Loan Intent", ["PERSONAL", "EDUCATION", "MEDICAL", "VENTURE", "HOMEIMPROVEMENT", "DEBTCONSOLIDATION"])
    
with col4:
    loan_grade = st.selectbox("Loan Grade", ["A", "B", "C", "D", "E", "F", "G"])
    cb_person_default_on_file = st.selectbox("Historical Default on File", ["Y", "N"])

if st.button("Calculate Credit Risk", type="primary", use_container_width=True):
    input_data = pd.DataFrame({
        'person_age': [person_age],
        'person_income': [person_income],
        'person_home_ownership': [person_home_ownership],
        'person_emp_length': [person_emp_length],
        'loan_intent': [loan_intent],
        'loan_grade': [loan_grade],
        'loan_amnt': [loan_amnt],
        'loan_int_rate': [loan_int_rate],
        'loan_percent_income': [loan_percent_income],
        'cb_person_default_on_file': [cb_person_default_on_file],
        'cb_person_cred_hist_length': [cb_person_cred_hist_length]
    })
    
    # Feature Invariance Alignment: 1. Encode categories explicitly
    input_encoded = pd.get_dummies(input_data, columns=categorical_cols)
    
    # Feature Invariance Alignment: 2. Reindex strictly against training geometric columns (fill empty generated columns with 0)
    input_aligned = input_encoded.reindex(columns=model_columns, fill_value=0)
    
    # Feature Invariance Alignment: 3. Scale numerical data uniformly
    input_aligned[num_cols] = scaler.transform(input_aligned[num_cols])
    
    # Predictive Inference Extraction
    prediction = model.predict(input_aligned)[0]
    probability = model.predict_proba(input_aligned)[0]
    
    st.markdown("---")
    st.subheader("Decision Output:")
    
    if prediction == 1:
        st.error(f"🚨 **Loan Denied (High Risk)**")
        st.write(f"The model's probability engine calculates a **{probability[1]*100:.1f}%** chance of catastrophic default.")
    else:
        st.success(f"✅ **Loan Approved (Low Risk)**")
        st.write(f"The model's probability engine calculates a **{probability[0]*100:.1f}%** chance of completely safe repayment.")
