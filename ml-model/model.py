import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

script_dir = Path(__file__).parent
file_path = script_dir / 'Financial_inclusion_dataset.csv'

# Import Data
df = pd.read_csv(file_path)

# Handle Ambiguous Values
cols_to_fix = ['marital_status', 'education_level', 'job_type']
ambiguous_vals = ['Dont know', 'Other/Dont know/RTA', 'Dont Know/Refuse to answer']

for col, val in zip(cols_to_fix, ambiguous_vals):
    df[col] = df[col].replace(val, np.nan)
    df[col] = df[col].fillna(df[col].mode()[0])

# Handle Outliers
pct_99 = df['household_size'].quantile(0.99)
df['household_size'] = np.where(df['household_size'] > pct_99, pct_99, df['household_size'])

# Feature Engineering & Encoding
df = df.drop('uniqueid', axis=1)

# Binary Encoding
le_dict = {}
binary_cols = ['location_type', 'cellphone_access', 'gender_of_respondent', 'bank_account']
for col in binary_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    le_dict[col] = le

# One-Hot Encoding
categorical_cols = ['country', 'relationship_with_head', 'marital_status', 'education_level', 'job_type']
df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

# Train Model
X = df.drop('bank_account', axis=1)
y = df['bank_account']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# Save Model and Column information
model_data = {
    'model': model,
    'columns': X.columns.tolist()
}
with open('financial_inclusion_model.pkl', 'wb') as f:
    pickle.dump(model_data, f)