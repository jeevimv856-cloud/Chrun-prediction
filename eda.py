import pandas as pd

df = pd.read_csv("telco.csv")

print(df.shape)

# How many customers left vs stayed
print(df["Churn Label"].value_counts())
print(df["Churn Label"].value_counts(normalize=True) * 100)

# Which columns have missing values
missing = df.isnull().sum()
print(missing[missing > 0])

# Churn rate by contract type
print(df.groupby("Contract")["Churn Label"].apply(lambda s: (s == "Yes").mean() * 100))