import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

# 1. Load Data
try:
    df = pd.read_csv('gig_credit_dataset_final.csv')
    print("Dataset loaded successfully.")
except Exception as e:
    print(f"Error loading dataset: {e}")
    exit()

# 2. Data Cleaning
df = df.dropna().drop_duplicates()
if 'Credit_Score' in df.columns:
    df = df.drop(columns=['Credit_Score'])

# 3. Derived Features
df['Income_Stability'] = 1 - df['Earnings_Volatility_Index']

# 4. Define Target and Features
X = df.drop(columns=['Default'])
y = df['Default']

# 5. Categorical Encoding (One-Hot)
X = pd.get_dummies(X, columns=['Platform_Category'], drop_first=True)

# 6. Save final Feature Columns to align App.py Inference EXACTLY with training data shapes
feature_cols = X.columns.tolist()
joblib.dump(feature_cols, 'feature_columns.pkl')
print(f"Feature columns saved. Count: {len(feature_cols)}")

# 7. Scale Numerical Features
scaler = StandardScaler()
numerical_cols = X.select_dtypes(include=['float64', 'int64']).columns
X[numerical_cols] = scaler.fit_transform(X[numerical_cols])

# Save the fitted Scaler
joblib.dump(scaler, 'scaler.pkl')
joblib.dump(numerical_cols, 'numerical_cols.pkl')
print("Scaler saved.")

# 8. Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=42)

# 9. Train Best Model (XGBoost consistently performs powerfully and offers robust SHAP tree interpretations)
print("Training XGBClassifier...")
model = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
model.fit(X_train, y_train)

# 10. Save the Model
joblib.dump(model, 'model.pkl')
print("Model saved to 'model.pkl'. Export pipeline complete!")
