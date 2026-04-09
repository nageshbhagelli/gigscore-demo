import numpy as np
import pandas as pd
import random

np.random.seed(42)

N = 8000

platforms = ["Delivery", "RideSharing", "Freelance"]

data = []

for i in range(N):

    # -------------------------
    # Platform & Work Activity
    # -------------------------
    platform = random.choice(platforms)

    tenure = np.random.randint(1, 60)

    if platform == "Freelance":
        earnings = np.random.normal(40000, 15000)
        volatility = np.random.uniform(0.4, 0.9)
    elif platform == "RideSharing":
        earnings = np.random.normal(30000, 9000)
        volatility = np.random.uniform(0.3, 0.6)
    else:
        earnings = np.random.normal(22000, 7000)
        volatility = np.random.uniform(0.2, 0.5)

    earnings = max(8000, earnings)

    active_days = np.random.randint(12, 30)
    hours = np.random.uniform(4, 12)

    completion_rate = np.clip(np.random.normal(0.88, 0.1), 0.5, 1.0)
    rating = np.clip(np.random.normal(4.3, 0.5), 2.5, 5.0)

    # -------------------------
    # Banking Behavior
    # -------------------------
    avg_balance = np.random.normal(earnings * 0.35, 6000)
    inward_txns = np.random.randint(15, 90)

    expenses_ratio = np.clip(np.random.normal(0.65, 0.15), 0.3, 1.1)

    rent_consistency = np.random.choice([0, 1], p=[0.35, 0.65])
    utility_delays = np.random.poisson(2)

    savings_ratio = np.clip(np.random.normal(0.18, 0.12), 0, 0.6)

    # -------------------------
    # Credit Behavior
    # -------------------------
    micro_loan_util = np.clip(np.random.normal(0.45, 0.3), 0, 1)
    recent_delays = np.random.poisson(1.5)
    credit_inquiries = np.random.randint(0, 8)

    # -------------------------
    # Engineered Features
    # -------------------------
    obligations = earnings * expenses_ratio
    income_to_obligation = earnings / (obligations + 1)

    wallet_usage = np.random.randint(10, 60)

    emergency_buffer = 1 if savings_ratio > 0.25 else 0

    # -------------------------
    # 🔥 UPDATED RISK SCORE
    # -------------------------
    risk_score = (
        (volatility * 2.0)
        + (recent_delays * 1.2)
        + (utility_delays * 0.7)
        + (micro_loan_util * 1.3)
        + (credit_inquiries * 0.4)
        + (expenses_ratio * 0.8)

        # 👇 NEW / STRONGER SIGNALS
        - (rating * 0.9)
        - (completion_rate * 1.0)
        - (active_days * 0.03)
        - (income_to_obligation * 0.7)
        - (emergency_buffer * 1.0)

        # 👇 NEW income effect (moderate, not dominant)
        - ((earnings / 50000) * 0.5)
    )

    # Add realistic noise
    risk_score += np.random.normal(0, 0.8)

    data.append([
        platform, tenure, earnings, volatility, active_days, hours,
        completion_rate, rating,
        avg_balance, inward_txns, expenses_ratio,
        rent_consistency, utility_delays, savings_ratio,
        micro_loan_util, recent_delays, credit_inquiries,
        income_to_obligation, wallet_usage, emergency_buffer,
        risk_score
    ])

# -------------------------
# Create DataFrame
# -------------------------
columns = [
    "Platform_Category",
    "Platform_Tenure_Months",
    "Average_Monthly_Earnings",
    "Earnings_Volatility_Index",
    "Active_Days_Per_Month",
    "Average_Daily_Hours_Logged",
    "Task_Completion_Rate",
    "Customer_Rating_Average",
    "Average_Monthly_Balance",
    "Monthly_Inward_Transactions",
    "Essential_Expenses_Ratio",
    "Rent_Payment_Consistency",
    "Utility_Bill_Payment_Delays",
    "Savings_to_Income_Ratio",
    "Micro_Loan_Utilization",
    "Recent_Payment_Delays_90_Days",
    "Credit_Inquiries_Count",
    "Income_to_Obligation_Ratio",
    "Wallet_Usage_Frequency",
    "Emergency_Buffer_Indicator",
    "Risk_Score"
]

df = pd.DataFrame(data, columns=columns)

# -------------------------
# Balanced Default
# -------------------------
threshold = df["Risk_Score"].quantile(0.75)
df["Default"] = (df["Risk_Score"] > threshold).astype(int)

# -------------------------
# Credit Score
# -------------------------
credit_score = (
    700
    - (df["Recent_Payment_Delays_90_Days"] * 35)
    - (df["Utility_Bill_Payment_Delays"] * 15)
    - (df["Micro_Loan_Utilization"] * 140)
    - (df["Earnings_Volatility_Index"] * 120)
    - (df["Credit_Inquiries_Count"] * 12)
    + (df["Customer_Rating_Average"] * 25)
    + (df["Task_Completion_Rate"] * 30)
    + (df["Income_to_Obligation_Ratio"] * 20)
    + (df["Emergency_Buffer_Indicator"] * 30)
)

credit_score += np.random.normal(0, 25, size=len(df))

df["Credit_Score"] = np.clip(credit_score, 300, 850).astype(int)

# Drop helper column
df.drop(columns=["Risk_Score"], inplace=True)

# Save
df.to_csv("gig_credit_dataset_final.csv", index=False)

# -------------------------
# Sanity Checks
# -------------------------
print("\nDefault Distribution:")
print(df["Default"].value_counts(normalize=True))

print("\nCredit Score Summary:")
print(df["Credit_Score"].describe())

print("\nTop Correlations with Default:")
print(df.corr(numeric_only=True)["Default"].sort_values(ascending=False))