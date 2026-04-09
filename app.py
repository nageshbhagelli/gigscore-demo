from flask import Flask, request, render_template
import joblib
import pandas as pd
import numpy as np
import shap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import uuid

app = Flask(__name__)

# Ensure static folder exists for saving images
os.makedirs('static', exist_ok=True)
os.makedirs('templates', exist_ok=True)

# Load persistent models and transformers
print("Loading Models...")
model = joblib.load('model.pkl')
scaler = joblib.load('scaler.pkl')
feature_cols = joblib.load('feature_columns.pkl')
numerical_cols = joblib.load('numerical_cols.pkl')
explainer = shap.TreeExplainer(model)
print("Models Loaded.")

# Helper dictionary to map features to human readable suggestions
SUGGESTIONS_MAP = {
    'Average_Monthly_Earnings': "Focus on consistently increasing your average monthly earnings by picking up higher-paying gigs.",
    'Earnings_Volatility_Index': "Try to stabilize your income by maintaining a steady schedule rather than experiencing sharp fluctuations.",
    'Active_Days_Per_Month': "Increasing your active working days per month will show higher reliability to lenders.",
    'Average_Daily_Hours_Logged': "Logging more consistent daily hours portrays a reliable work ethic.",
    'Task_Completion_Rate': "Ensure you complete the gigs you accept; dropping your completion rate negatively affects your reliability score.",
    'Customer_Rating_Average': "Focus on improving customer ratings by maintaining high service quality and communication.",
    'Average_Monthly_Balance': "Maintain a higher average balance in your account to build a stronger financial buffer.",
    'Rent_Payment_Consistency': "Ensure your rent is paid consistently on time every month.",
    'Utility_Bill_Payment_Delays': "Avoid delays in your utility bills; pay them off immediately to boost your financial footprint.",
    'Savings_to_Income_Ratio': "Try to save a higher percentage of your income to improve your savings-to-income ratio.",
    'Recent_Payment_Delays_90_Days': "Prioritize paying off any recent delays (last 90 days) as they severely impact risk assessment.",
    'Credit_Inquiries_Count': "Avoid applying for too many micro-loans or credit tracks in a short burst.",
    'Income_to_Obligation_Ratio': "Reduce your existing financial obligations or boost your income to balance this ratio.",
    'Micro_Loan_Utilization': "Try not to max out your current micro-loans to show lower dependency on credit.",
    'Platform_Tenure_Months': "Staying longer on the same gig platform builds a longer history of trust.",
    'Emergency_Buffer_Indicator': "Build a larger emergency fund buffer (savings) to lower systemic risk.",
    'Income_Stability': "Your income stability is flagging; try to earn the same rough target every week to build consistency."
}


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Extract raw data from form
        data = request.form.to_dict()
        
        # Build DataFrame with an index
        input_data = {
            'Platform_Category': data.get('Platform_Category', 'Delivery'),
            'Platform_Tenure_Months': float(data.get('Platform_Tenure_Months', 0)),
            'Average_Monthly_Earnings': float(data.get('Average_Monthly_Earnings', 0)),
            'Earnings_Volatility_Index': float(data.get('Earnings_Volatility_Index', 0)),
            'Active_Days_Per_Month': float(data.get('Active_Days_Per_Month', 0)),
            'Average_Daily_Hours_Logged': float(data.get('Average_Daily_Hours_Logged', 0)),
            'Task_Completion_Rate': float(data.get('Task_Completion_Rate', 0)),
            'Customer_Rating_Average': float(data.get('Customer_Rating_Average', 0)),
            'Average_Monthly_Balance': float(data.get('Average_Monthly_Balance', 0)),
            'Monthly_Inward_Transactions': float(data.get('Monthly_Inward_Transactions', 0)),
            'Essential_Expenses_Ratio': float(data.get('Essential_Expenses_Ratio', 0)),
            'Rent_Payment_Consistency': float(data.get('Rent_Payment_Consistency', 0)),
            'Utility_Bill_Payment_Delays': float(data.get('Utility_Bill_Payment_Delays', 0)),
            'Savings_to_Income_Ratio': float(data.get('Savings_to_Income_Ratio', 0)),
            'Micro_Loan_Utilization': float(data.get('Micro_Loan_Utilization', 0)),
            'Recent_Payment_Delays_90_Days': float(data.get('Recent_Payment_Delays_90_Days', 0)),
            'Credit_Inquiries_Count': float(data.get('Credit_Inquiries_Count', 0)),
            'Income_to_Obligation_Ratio': float(data.get('Income_to_Obligation_Ratio', 0)),
            'Wallet_Usage_Frequency': float(data.get('Wallet_Usage_Frequency', 0)),
            'Emergency_Buffer_Indicator': float(data.get('Emergency_Buffer_Indicator', 0))
        }
        
        df_input = pd.DataFrame([input_data])
        
        # Apply Derived Feature
        df_input['Income_Stability'] = 1 - df_input['Earnings_Volatility_Index']
        
        # Start matching the training columns architecture exactly
        # Note: One-hot encoding creates specific columns like Platform_Category_Freelance
        # If missing, fill with 0
        df_input = pd.get_dummies(df_input, columns=['Platform_Category'], drop_first=False)
        
        # We must align with feature_cols exactly!
        # Reconstruct the DataFrame with trailing features as 0s if they weren't matched in the dummy
        for col in feature_cols:
            if col not in df_input.columns:
                df_input[col] = 0
                
        # Reorder to match model
        df_input = df_input[feature_cols]
        
        # Scale Numerical features using the loaded scaler
        df_input[numerical_cols] = scaler.transform(df_input[numerical_cols])

        # Prediction
        prob_default = model.predict_proba(df_input)[0][1]
        
        # Generate Credit Score (300 to 850 scale)
        gigscore = int(300 + (1 - prob_default) * 550)
        
        # XAI SHAP Explanation
        shap_values = explainer(df_input)
        shap_res = shap_values[0] # First and only sample
        
        # We want to find the top features pushing the risk UP (positive SHAP values for default risk)
        # So we sort shap values by highest value
        # Extract features pushing risk
        feature_impacts = list(zip(feature_cols, shap_res.values))
        bad_impacts = sorted([x for x in feature_impacts if x[1] > 0], key=lambda x: x[1], reverse=True)
        
        suggestions = []
        for impact in bad_impacts[:3]: # Take Top 3 harmful
            feat_name = impact[0]
            if feat_name in SUGGESTIONS_MAP:
                suggestions.append(SUGGESTIONS_MAP[feat_name])
            elif feat_name.startswith("Platform_Category"):
                suggestions.append("Consider diversifying the gig platform categories you work across to stabilize predictive models.")
                
        # Handle case where user is perfect and has no bad impacts!
        if not suggestions:
            suggestions.append("Your profile is perfect. Keep up the phenomenal gig economy performance!")
            
        # Generate waterfall plot image
        plt.clf() # Clear previous plot
        shap.plots.waterfall(shap_res, show=False)
        plot_filename = f"shap_{uuid.uuid4().hex[:6]}.png"
        plot_path = os.path.join('static', plot_filename)
        plt.tight_layout()
        plt.savefig(plot_path, bbox_inches='tight', facecolor='white')
        plt.close()
        
        return render_template(
            'result.html', 
            gigscore=gigscore, 
            prob_default=round(prob_default * 100, 1),
            suggestions=suggestions,
            plot_url=plot_path
        )

    except Exception as e:
        print(f"Error during prediction: {e}")
        return f"An error occurred: {e}", 500


if __name__ == '__main__':
    # Start the server on port 5000
    app.run(debug=True, port=5000)
