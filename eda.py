
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Load dataset
df = pd.read_csv("dataset/set4_delivery_status.csv")

# 2. Display first 5 records
print("\nFirst 5 Records:")
print(df.head())

# 3. Dataset shape
print("\nDataset Shape:")
print(df.shape)

# 4. Data types
print("\nData Types:")
print(df.dtypes)

# 5. Statistical summary
print("\nStatistical Summary:")
print(df.describe(include="all"))

# 6. Missing values
print("\nMissing Values:")
print(df.isnull().sum())

# 7. Duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())

# 8. Target distribution
print("\nDelivery Status Distribution:")
print(df["delivery_status"].value_counts())

# Plot 1: Delivery status distribution
sns.countplot(data=df, x="delivery_status")
plt.title("Delivery Status Distribution")
plt.xlabel("Delivery Status")
plt.ylabel("Number of Orders")
plt.savefig("delivery_distribution.png")
plt.show()

# Plot 2: Distance vs delivery status
sns.boxplot(data=df, x="delivery_status",
            y="delivery_distance_km")
plt.title("Delivery Distance vs Delivery Status")
plt.savefig("distance_vs_status.png")
plt.show()
