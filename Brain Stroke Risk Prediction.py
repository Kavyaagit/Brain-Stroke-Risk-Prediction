# Import necessary libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset (update the path if necessary)
url = "C:/Users/Acer/Downloads/archive (4).csv/healthcare-dataset-stroke-data.csv"
data = pd.read_csv(url)

# Display the first few rows of the dataset
print("Data Overview:")
print(data.head())

# Data preprocessing
# Fill missing BMI values with the mean
data['bmi'] = data['bmi'].fillna(data['bmi'].mean())

# One-hot encoding for categorical variables
data = pd.get_dummies(data, drop_first=True)

# Features and target variable
X = data.drop('stroke', axis=1)  # Features
y = data['stroke']  # Target variable

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Feature scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Model training
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Model evaluation
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Visualization of feature importances
importance = model.feature_importances_
features = X.columns
feature_importance_df = pd.DataFrame({'Feature': features, 'Importance': importance})
feature_importance_df = feature_importance_df.sort_values(by='Importance', ascending=False)

# Plotting the feature importance
plt.figure(figsize=(10, 6))
sns.barplot(x='Importance', y='Feature', data=feature_importance_df)
plt.title('Feature Importance in Stroke Prediction')
plt.xlabel('Importance')
plt.ylabel('Feature')
plt.show()

# Scatter plot for 'age' vs 'avg_glucose_level' colored by 'stroke'
plt.figure(figsize=(10, 6))
sns.scatterplot(x='age', y='avg_glucose_level', hue='stroke', data=data, palette='coolwarm', edgecolor='w', s=100)
plt.title('Age vs Avg Glucose Level (Colored by Stroke Outcome)', fontsize=16)
plt.xlabel('Age', fontsize=14)
plt.ylabel('Avg Glucose Level', fontsize=14)
plt.legend(title='Stroke', loc='upper right')
plt.grid(True)
plt.show()

# Donut graph for the distribution of stroke cases
stroke_counts = data['stroke'].value_counts()
labels = ['No Stroke', 'Stroke']
colors = ['#1f77b4', '#ff7f0e']

plt.figure(figsize=(8, 6))
plt.pie(stroke_counts, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90, wedgeprops={'width': 0.4})
plt.title('Distribution of Stroke vs Non-Stroke Cases (Donut Chart)', fontsize=16)
plt.show()
