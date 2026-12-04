import pandas as pd

df = pd.read_csv("telco.csv")

# 1. Make the target column: 1 = left, 0 = stayed
df["Churn"] = (df["Churn Label"] == "Yes").astype(int)

# 2. Fill the blanks with meaningful words
df["Offer"] = df["Offer"].fillna("No Offer")
df["Internet Type"] = df["Internet Type"].fillna("No Internet")

# 3. Drop columns that give the answer away
leak_cols = ["Churn Label", "Churn Score", "Customer Status",
             "Churn Category", "Churn Reason", "Satisfaction Score"]

# 4. Drop columns that are not useful for prediction
useless_cols = ["Customer ID", "Country", "State", "City", "Zip Code",
                "Latitude", "Longitude", "Population", "Quarter", "CLTV"]

df = df.drop(columns=leak_cols + useless_cols)

# 5. Check the result
print(df.shape)
print("Missing values left:", df.isnull().sum().sum())
print(df["Churn"].value_counts())

# 6. Save the clean file
df.to_csv("clean_churn.csv", index=False)
print("Saved clean_churn.csv")