# Customer Churn Prediction

Predicts which telecom customers are likely to leave, and shows the main reasons why. Includes a Streamlit app to test a customer's churn risk.

![App screenshot](app-screenshot.png)

## Key findings
- Dataset: 7,043 telecom customers, 26.5% churned.
- Month-to-month customers churn at 45.8%, compared to 2.5% for two-year contracts.
- Top churn drivers: tenure, contract type, number of referrals and monthly charge.

## Data leakage fix
The first model scored an unrealistic 0.99 ROC-AUC. Columns that are only known after a customer leaves (Satisfaction Score, Churn Score, Churn Reason, Churn Category, Customer Status) were removed. The realistic result is below.

## Results
| Model | ROC-AUC | Recall (churned customers) |
|---|---|---|
| Logistic Regression | 0.909 | 87% |
| Random Forest | 0.902 | 75% |

## Tech used
Python, Pandas, Scikit-learn, Streamlit

## Project files
- `eda.py`: explore the data
- `clean.py`: clean the data and remove leakage columns
- `model.py`: train and compare the models
- `train_model.py`: train and save the final model for the app
- `app.py`: Streamlit app

## How to run
1. Download the dataset "Telco Customer Churn" (IBM) from Kaggle and save it as `telco.csv` in this folder.
2. Install the libraries: `python -m pip install -r requirements.txt`
3. Run in order:
   ```
   python clean.py
   python model.py
   python train_model.py
   python -m streamlit run app.py
   ```