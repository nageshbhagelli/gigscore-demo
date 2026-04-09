import numpy as np
import pandas as pd
import random

np.random.seed(42)

N = 8000  # dataset size

# -----------------------------
# Helper Functions
# -----------------------------
def clip(val, low, high):
    return max(low, min(val, high))


def generate_platform():
    return np.random.choice(
        ["Delivery", "RideSharing", "Freelance"],
        p=[0.4, 0.35, 0.25]
    )


def generate_income(platform):
    if platform == "Delivery":
        base = np.random.normal(25000, 5000)
        volatility = np.random.uniform(0.15, 0.35)
    elif platform == "RideSharing":
        base = np.random.normal(30000, 7000)
        volatility = np.random.uniform(0.2, 0.4)
    else:  # Freelance
        base = np.random.normal(40000, 12000)
        volatility = np.random.uniform(0.3, 0.6)

    return max(8000, base), volatility


# -----------------------------
# Data Generation
# -----------------------------
data = []

for i in range(N):

    # -------------------------
    # Platform & Work Activity
    # -------------------------
    platform = generate_platform()
    tenure = np.random.randint(1, 60)

    income, volatility = generate_income(platform)

    active_days = np.random.randint(12, 30)
    daily_hours = np.random.uniform(4, 12)

    completion_rate = np.random.uniform(0.75, 0.98)

    rating = clip(np.random.normal(4.3, 0.4), 3.0, 5.0)

    # -------------------------
    # Banking Behavior
    # -------------------------
    avg_balance = np.random.normal(0.4 * income, 5000)

    inward_txn = int(np.random.normal(25, 10))

    expenses_ratio = np.random.uniform(0.5, 0.9)

    rent_consistency = np.random.uniform(0.6, 1.0)

    utility_delay = np.random.poisson(1)

    savings_ratio = clip(1 - expenses_ratio + np.random.uniform(-0.05, 0.1), 0, 0.5)

    # -------------------------
    # Alternative Credit
    # -------------------------
    micro_loan_util = np.random.uniform(0, 1)

    recent_delays = np.random.poisson(1)

    inquiries = np.random.randint(0, 6)

    # -------------------------
    # Derived Features
    # -------------------------
    obligations = income * expenses_ratio
    income_to_obligation = income / (obligations + 1)

    wallet_usage = np.random.uniform(0.3, 1.0)

    emergency_buffer = 1 if savings_ratio > 0.2 else 0

    # -------------------------
    # RISK ENGINE (CORE LOGIC)
    # -------------------------
    risk_score = (
        (volatility * 2.5)
        + (recent_delays * 0.8)
        + (micro_loan_util * 1.2)
        + (utility_delay * 0.5)
        + ((1 - rent_consistency) * 1.5)
        + (inquiries * 0.3)
        - (rating * 0.7)
        - (income_to_obligation * 0.5)
        - (savings_ratio * 1.5)
    )

    # Add noise
    risk_score += np.random.normal(0, 0.5)

    # -------------------------
    # Default Label
    # -------------------------
    default = 1 if risk_score > 2.5 else 0

    # -------------------------
    # Credit Score
    # -------------------------
    credit_score = (
        750
        - (recent_delays * 25)
        - (micro_loan_util * 120)
        - (utility_delay * 15)
        - (inquiries * 10)
        + (rating * 30)
        + (income_to_obligation * 20)
        + (savings_ratio * 100)
        - (volatility * 80)
    )

    credit_score += np.random.normal(0, 20)

    credit_score = int(clip(credit_score, 300, 850))

    # -------------------------
    # Append Row
    # -------------------------
    data.append([
        platform, tenure, income, volatility, active_days, daily_hours,
        completion_rate, rating,
        avg_balance, inward_txn, expenses_ratio,
        rent_consistency, utility_delay, savings_ratio,
        micro_loan_util, recent_delays, inquiries,
        income_to_obligation, wallet_usage, emergency_buffer,
        credit_score, default
    ])

# -----------------------------
# Create DataFrame
# -----------------------------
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
    "Credit_Score",
    "Default"
]

df = pd.DataFrame(data, columns=columns)

# -----------------------------
# Save Dataset
# -----------------------------
df.to_csv("gig_credit_dataset.csv", index=False)

print("Dataset generated successfully!")
print(df.head())