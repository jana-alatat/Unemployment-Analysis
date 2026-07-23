import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

plt.style.use("ggplot")
sns.set_theme(style="whitegrid")

# Load Dataset
df = pd.read_csv("Unemployment_Rate_upto_11_2020.csv")

# Data Exploration
print("="*60)
print("First 5 Rows")
print(df.head())

print("\n" + "="*60)
print("Dataset Shape")
print(df.shape)

print("\n" + "="*60)
print("Column Names")
print(df.columns)

print("\n" + "="*60)
print("Dataset Info")
print(df.info())

print("\n" + "="*60)
print("Statistical Summary")
print(df.describe())

# Data Cleaning
df.columns = df.columns.str.strip()

df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)

print("\nMissing Values")
print(df.isnull().sum())

df.dropna(inplace=True)

print("\nDuplicate Rows:", df.duplicated().sum())
df.drop_duplicates(inplace=True)

print("\nCleaned Dataset Shape:", df.shape)

# Average Unemployment by Region
region_mean = df.groupby("Region")["Estimated Unemployment Rate (%)"].mean().sort_values()

plt.figure(figsize=(15,6))
sns.barplot(x=region_mean.index,
            y=region_mean.values,
            palette="viridis")

plt.xticks(rotation=90)
plt.xlabel("Region")
plt.ylabel("Average Unemployment Rate (%)")
plt.title("Average Unemployment Rate by Region")
plt.show()

# Monthly Trend
df["Month"] = df["Date"].dt.month_name()

monthly = df.groupby("Month")["Estimated Unemployment Rate (%)"].mean()

months = [
    "January","February","March","April",
    "May","June","July","August",
    "September","October","November","December"
]

monthly = monthly.reindex(months)

plt.figure(figsize=(10,5))
monthly.plot(marker="o")
plt.title("Monthly Average Unemployment Rate")
plt.ylabel("Average Rate (%)")
plt.grid(True)
plt.show()

# Time Trend
plt.figure(figsize=(12,5))

sns.lineplot(
    data=df,
    x="Date",
    y="Estimated Unemployment Rate (%)",
    marker="o"
)

plt.axvline(
    pd.to_datetime("2020-03-01"),
    color="red",
    linestyle="--",
    label="COVID-19"
)

plt.legend()
plt.title("Unemployment Trend During COVID-19")
plt.show()

# COVID-19 Analysis
before = df[df["Date"] < "2020-03-01"]

after = df[df["Date"] >= "2020-03-01"]

before_avg = before["Estimated Unemployment Rate (%)"].mean()

after_avg = after["Estimated Unemployment Rate (%)"].mean()

print("\nAverage Unemployment Before COVID :", round(before_avg,2))
print("Average Unemployment After COVID  :", round(after_avg,2))

comparison = pd.DataFrame({
    "Period":["Before COVID","After COVID"],
    "Average Rate":[before_avg,after_avg]
})

plt.figure(figsize=(6,5))

sns.barplot(
    data=comparison,
    x="Period",
    y="Average Rate",
    palette="Set2"
)

plt.title("COVID-19 Impact on Unemployment")
plt.show()

# Top 10 Regions
top10 = region_mean.sort_values(ascending=False).head(10)

plt.figure(figsize=(10,6))

sns.barplot(
    x=top10.values,
    y=top10.index,
    palette="rocket"
)

plt.title("Top 10 Highest Unemployment Regions")
plt.xlabel("Average Rate (%)")
plt.show()

# Key Insights
print("\n" + "="*60)
print("KEY INSIGHTS")
print("="*60)

print("Highest Unemployment Region:")
print(region_mean.idxmax())

print("\nLowest Unemployment Region:")
print(region_mean.idxmin())

print("\nAverage Unemployment Rate:")
print(round(df["Estimated Unemployment Rate (%)"].mean(),2),"%")

# Policy Recommendations
print("\n" + "="*60)
print("POLICY RECOMMENDATIONS")
print("="*60)

print("""
1. Strengthen employment programs during economic crises.
2. Increase investments in regions with consistently high unemployment.
3. Promote skill development and vocational training.
4. Support small businesses to create new jobs.
5. Improve unemployment benefits during pandemics.
6. Encourage rural and urban employment initiatives.
""")
