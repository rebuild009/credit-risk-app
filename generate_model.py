
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import pickle
import os

# Load data
df = pd.read_csv('german_credit_data.csv', index_col=0)

# Clean
df['Saving accounts'] = df['Saving accounts'].fillna('unknown')
df['Checking account'] = df['Checking account'].fillna('unknown')

# Encode
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
cat_cols = ['Sex', 'Housing', 'Saving accounts', 'Checking account', 'Purpose']
for col in cat_cols:
    df[col] = le.fit_transform(df[col])

df['Risk'] = df['Risk'].map({'good': 0, 'bad': 1})
df['Credit per Duration'] = df['Credit amount'] / df['Duration']
df['Age Group'] = pd.cut(df['Age'], bins=[0,25,45,100], labels=[0,1,2]).astype(int)

# Split & Scale
X = df.drop('Risk', axis=1)
y = df['Risk']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

# Train
model = LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced')
model.fit(X_train_scaled, y_train)

# Save
os.makedirs('models', exist_ok=True)
pickle.dump(model, open('models/credit_risk_model.pkl', 'wb'))
pickle.dump(scaler, open('models/credit_risk_scaler.pkl', 'wb'))
print("✅ Model and scaler saved successfully!")