import pickle

import numpy as np
import pandas as pd
import streamlit as st

# Load the trained model and column names
with open('financial_inclusion_model.pkl', 'rb') as file:
        model_data = pickle.load(file)
model = model_data['model']
model_columns = model_data['columns']

st.title("Financial Inclusion Prediction App")
st.write("Enter the individual's details to predict if they are likely to have a bank account.")

# --- Input Form ---
with st.form("prediction_form"):
    country = st.selectbox("Country", ["Kenya", "Rwanda", "Tanzania", "Uganda"])
    year = st.selectbox("Year", [2016, 2017, 2018])
    location_type = st.selectbox("Location Type", ["Rural", "Urban"])
    cellphone_access = st.selectbox("Cellphone Access", ["Yes", "No"])
    household_size = st.number_input("Household Size", min_value=1, max_value=25, value=3)
    age_of_respondent = st.number_input("Age", min_value=16, max_value=100, value=25)
    gender_of_respondent = st.selectbox("Gender", ["Female", "Male"])
    relationship_with_head = st.selectbox("Relationship with Head", 
        ['Spouse', 'Head of Household', 'Other relative', 'Child', 'Parent', 'Other non-relatives'])
    marital_status = st.selectbox("Marital Status", 
        ['Married/Living together', 'Widowed', 'Single/Never Married', 'Divorced/Seperated'])
    education_level = st.selectbox("Education Level", 
        ['Secondary education', 'No formal education', 'Vocational/Specialised training', 
         'Primary education', 'Tertiary education'])
    job_type = st.selectbox("Job Type", 
        ['Self employed', 'Government Dependent', 'Formally employed Private', 'Informally employed', 
         'Formally employed Government', 'Farming and Fishing', 'Remittance Dependent', 'Other Income', 'No Income'])
    
    submit_val = st.form_submit_button("Predict")

if submit_val:
    # Initialize a dataframe with all zeros for the model columns
    input_data = pd.DataFrame(0, index=[0], columns=model_columns)
    
    # Fill numeric and simple mapped values
    input_data['year'] = year
    input_data['household_size'] = household_size
    input_data['age_of_respondent'] = age_of_respondent
    
    # Binary mappings (Match the LabelEncoder logic: No/Female=0, Yes/Male=1 usually, 
    # but based on sorting: Female=0, Male=1; No=0, Yes=1; Rural=0, Urban=1)
    input_data['location_type'] = 1 if location_type == 'Urban' else 0
    input_data['cellphone_access'] = 1 if cellphone_access == 'Yes' else 0
    input_data['gender_of_respondent'] = 1 if gender_of_respondent == 'Male' else 0
    
    # One-Hot Encoding Mappings
    # For columns dropped by drop_first=True, we do nothing if the selected value is the reference category.
    # Otherwise, we set the specific column to 1.
    
    # Helper to set column
    def set_col(prefix, val):
        col_name = f"{prefix}_{val}"
        if col_name in input_data.columns:
            input_data[col_name] = 1
            
    set_col('country', country)
    set_col('relationship_with_head', relationship_with_head)
    set_col('marital_status', marital_status)
    set_col('education_level', education_level)
    set_col('job_type', job_type)
    
    # --- Prediction ---
    prediction = model.predict(input_data)
    
    if prediction[0] == 1:
        st.success("Prediction: The individual is **likely** to have a bank account.")
    else:
        st.warning("Prediction: The individual is **unlikely** to have a bank account.")