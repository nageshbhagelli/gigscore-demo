# GigScore: Predictive Credit Scoring for Gig Workers

GigScore is an end-to-end Machine Learning pipeline and Web Application designed to predict default risks and generate custom Credit Scores (scaled 300 to 850) for workers in the Gig Economy (Freelancers, Delivery Partners, Ride-Share drivers). 

Rather than working exclusively as a black-box machine learning model, the application utilizes **XAI (Explainable AI)** natively via `SHAP`. It autonomously translates complex mathematical decisions into plain-English feedback on the dashboard, telling workers exactly what positive and negative factors are dynamically driving their Credit Score.

## 🚀 Features

- **XGBoost Inference Engine:** Handles 20 specific socio-economic and behavioural variables distinct to freelance gig conditions.
- **Flask Backend & Model Decoupling:** Uses `joblib` persistent model architectures out of the box so predictions run blazingly fast in the browser without retraining. 
- **Explainable AI (SHAP):** Dynamically builds feature-impact waterfall charts directly in the web UI.
- **Premium UI:** Designed natively with sleek Glassmorphism panels, CSS gradient hover animations, and intuitive UI data entry bounded by real-world numerical constraints.

---

## 🛠️ Installation & Setup

Ensure you have Python 3.8+ installed on your system.

### 1. Clone the repository
```bash
git clone https://github.com/nageshbhagelli/gigscore-demo.git
cd gigscore-demo
```
*(If you are running from a local folder simply navigate to your folder natively).*

### 2. Install dependencies
Install the required tools (`Flask`, `xgboost`, `shap`, `scikit-learn`, `pandas`, `joblib`, etc.):
```bash
pip install -r requirements.txt
```

---

## 🎮 Running the Web Application

The application comes pre-packaged with a trained model output. You can immediately launch the web server via the CLI:
```bash
python app.py
```
Open your locally hosted server in any browser via: **`http://127.0.0.1:5000`**

### Re-Training the Model (Optional)
If you wish to alter the base parameter training thresholds (utilizing your own configured CSV records):
1. Make sure your raw dataset replaces `gig_credit_dataset_final.csv`.
2. Run the decoupled training script to automatically update the deployment environment:
```bash
python train_model.py
```
*(This instantaneously modifies `model.pkl`, `scaler.pkl`, and `feature_columns.pkl` with the fresh engine data mapped explicitly for `app.py` ingestion).*

---

## 📁 Repository Architecture

```text
├── app.py                      # Flask Server + SHAP API inference router
├── train_model.py              # ML Engine pipeline generating architecture `.pkl`s
├── gig_credit_dataset_final.csv# Training & Evaluation Data
├── feature_columns.pkl         # Output matrix variables mapping logic
├── model.pkl                   # Exported XGBoost Ensemble tree
├── scaler.pkl                  # Exported SKLearn StandardScaler constraints
├── templates/
│   ├── index.html              # Frontend UI Prediction Form
│   └── result.html             # Frontend Output Dashboard UI (Model mapping + SHAP rendering)
└── static/
    ├── style.css               # Glassmorphism aesthetic CSS mapping
    └── shap_<dynamic>.png      # Dynamic Matplotlib background renderer
```

If you find this repository useful for predictive algorithmic architectures, feel free to submit a PR or open issues for enhancements!
