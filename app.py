import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Churn Predictor", page_icon="📉")

bundle = joblib.load("churn_model.joblib")
model = bundle["model"]
columns = bundle["columns"]
defaults = bundle["defaults"]
options = bundle["options"]

st.title("📉 Customer Churn Predictor")
st.write("Enter the customer's details to see how likely they are to leave.")

col1, col2 = st.columns(2)
with col1:
    tenure = st.slider("Tenure (months)", 0, 72, 12)
    monthly = st.slider("Monthly charge", 15, 125, 70)
    referrals = st.slider("Number of referrals", 0, 11, 0)
    age = st.slider("Age", 18, 90, 40)
with col2:
    contract = st.selectbox("Contract", options["Contract"])
    internet_type = st.selectbox("Internet type", options["Internet Type"])
    payment = st.selectbox("Payment method", options["Payment Method"])
    paperless = st.selectbox("Paperless billing", ["Yes", "No"])
    married = st.selectbox("Married", ["Yes", "No"])

if st.button("Predict churn risk"):
    row = defaults.copy()
    row.update({
        "Tenure in Months": tenure,
        "Monthly Charge": monthly,
        "Number of Referrals": referrals,
        "Referred a Friend": "Yes" if referrals > 0 else "No",
        "Age": age,
        "Under 30": "Yes" if age < 30 else "No",
        "Senior Citizen": "Yes" if age >= 65 else "No",
        "Contract": contract,
        "Internet Type": internet_type,
        "Internet Service": "No" if internet_type == "No Internet" else "Yes",
        "Payment Method": payment,
        "Paperless Billing": paperless,
        "Married": married,
        "Total Charges": monthly * tenure,
        "Total Revenue": monthly * tenure,
        "Total Long Distance Charges":
            defaults["Avg Monthly Long Distance Charges"] * tenure,
    })

    X_new = pd.DataFrame([row])[columns]
    prob = float(model.predict_proba(X_new)[0][1])

    st.metric("Churn risk", f"{prob * 100:.1f}%")
    st.progress(prob)

    if prob >= 0.6:
        st.error("High risk: this customer is likely to leave. Offer a retention deal or a longer contract.")
    elif prob >= 0.3:
        st.warning("Medium risk: keep an eye on this customer and check in with them.")
    else:
        st.success("Low risk: this customer is likely to stay.")

st.caption("Built with Python, Scikit-learn and Streamlit.")