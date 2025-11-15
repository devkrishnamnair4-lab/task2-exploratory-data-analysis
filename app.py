import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("titanic.csv")

# Summary statistics
print("Summary Statistics:")
print(df.describe())

# Missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Histograms
df.hist(figsize=(10, 8))
plt.tight_layout()
plt.savefig("outputs/histograms.png")

# Boxplots
plt.figure(figsize=(10, 5))
sns.boxplot(data=df.select_dtypes(include='number'))
plt.savefig("outputs/boxplots.png")

# Correlation heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(df.corr(), annot=True, fmt=".2f")
plt.savefig("outputs/correlation_heatmap.png")

print("EDA Completed. Check outputs folder.")
