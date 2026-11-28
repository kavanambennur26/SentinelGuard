# 🛡️ SentinelGuard
## Banking Fraud Intelligence Platform

SentinelGuard is a Machine Learning-based credit card fraud detection platform designed to identify suspicious financial transactions using advanced classification techniques.

The platform combines a tuned XGBoost model, explainable AI, fraud risk analysis, and a REST API to support intelligent transaction monitoring.

## 🚀 Key Features

- Credit card fraud detection using Machine Learning.
- Logistic Regression baseline model.
- Tuned XGBoost classification model.
- SMOTE-based handling of class imbalance.
- Hyperparameter optimization using GridSearchCV.
- Decision threshold optimization.
- Model explainability using SHAP.
- Interactive Streamlit dashboard.
- FastAPI REST API for predictions.
- Transaction risk analysis.
- Data drift analysis.
- Prediction latency benchmarking.
- CSV upload and downloadable prediction results.

## 🧠 Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- XGBoost
- Imbalanced-learn
- SHAP
- Streamlit
- FastAPI
- Uvicorn
- Matplotlib
- Joblib

## 📊 Dataset

The project uses the Credit Card Fraud Detection dataset.

- Original transactions: 284,807
- Transactions after duplicate removal: 283,726
- Legitimate transactions: 283,253
- Fraudulent transactions: 473
- Features: 30

The dataset contains anonymized transaction features (V1–V28), Time, and Amount.

## 📈 Model Performance

The tuned XGBoost model achieved the following results on the held-out test dataset:

| Metric | Result |
|---|---:|
| Accuracy | 99.95% |
| Precision | 95.89% |
| Recall | 73.68% |
| F1 Score | 83.33% |
| False Positive Rate | 0.0053% |
| Average Prediction Latency | 2.83 ms |

**Note:** Recall is currently below the project's 85% target. These results are reported transparently.

## 🔍 Explainable AI

SHAP is integrated to help interpret model predictions and understand the contribution of individual transaction features.

Generated visualizations:
- `shap_summary.png`
- `shap_transaction_explanation.png`

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/kavanambennur26/SentinelGuard.git
cd SentinelGuard
```

Create and activate a virtual environment:

```bash
python -m venv venv
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## ▶️ Run the Application

Start the Streamlit dashboard:

```bash
streamlit run app.py
```

Start the FastAPI backend in another terminal:

```bash
uvicorn api:app --reload
```

Open the API documentation:

```text
http://127.0.0.1:8000/docs
```

## 📁 Project Structure

```text
SentinelGuard/
│
├── app.py
├── api.py
├── train_models.py
├── explain_model.py
├── benchmark_latency.py
├── sentinelguard_xgboost_tuned.pkl
├── shap_summary.png
├── shap_transaction_explanation.png
├── requirements.txt
├── README.md
│
├── data/
│   └── creditcard.csv
│
└── other project files
```

## ⚠️ Limitations and Future Enhancements

- Improve fraud recall while maintaining a low false-positive rate.
- Implement real-time production drift monitoring.
- Integrate Prometheus and Grafana monitoring.
- Explore AWS cloud deployment.
- Perform load and stress testing.
- Extend transaction analysis with additional banking metadata.

## 👨‍💻 Project

**SentinelGuard – Banking Fraud Intelligence Platform**

Developed as part of an AI/ML project portfolio.

### API Load Testing (Docker)

The Dockerized FastAPI prediction endpoint was tested with 100 sequential requests.

| Metric | Result |
|---|---:|
| Total Requests | 100 |
| Successful Requests | 100 |
| Failed Requests | 0 |
| Average Response Time | 18.98 ms |
| Median Response Time | 15.76 ms |
| Minimum Response Time | 10.64 ms |
| Maximum Response Time | 124.10 ms |

All 100 requests completed successfully in this sequential test.
These results represent a basic API load test, not a concurrent
stress test.
