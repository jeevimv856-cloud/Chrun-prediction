import pandas as pd

df = pd.read_csv("telco.csv")
print(df.groupby("Satisfaction Score")["Churn Label"].apply(lambda s: (s == "Yes").mean() * 100))