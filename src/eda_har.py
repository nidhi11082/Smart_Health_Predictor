import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv('data/train.csv')

print("✅ Dataset loaded successfully!")
print("Shape:", df.shape)
print(df.head())

# Check missing values
print("Missing values:", df.isnull().sum().sum())

# View all activities
print("Unique activities:", df['Activity'].unique())

# Visualize class distribution
plt.figure(figsize=(10, 4))
sns.countplot(x='Activity', data=df)
plt.title('Activity Distribution')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Correlation heatmap (first 10 features)
plt.figure(figsize=(8,6))
sns.heatmap(df.iloc[:, :10].corr(), annot=True, fmt='.2f', cmap='coolwarm')
plt.title('Correlation Heatmap (First 10 features)')
plt.show()

print("✅ EDA complete!")
