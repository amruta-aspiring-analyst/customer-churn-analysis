import pandas as pd
df = pd.read_excel("Telco_customer_churn.xlsx")
print(df.head())
print(df.shape)
print(df.columns)
print(df.info())
print(df['Churn Label'].value_counts())
print(df.isnull().sum)
print(df['Total Charges'])
df['Total Charges'] = pd.to_numeric(df['Total Charges'], errors='coerce')
print(df.isnull().sum())
df.dropna(subset=['Total Charges'])
df['Churn Label'] = df['Churn Label'].map({'Yes':1, 'No':0})
print(pd.crosstab(df['Gender'], df['Churn Label']))
print(pd.crosstab(df['Contract'], df['Churn Label']))

import seaborn as sns
import matplotlib.pyplot as plt
sns.boxplot(x='Churn Label',y='Monthly Charges', data=df)
plt.show()
print(pd.crosstab(df['Contract'], df['Churn Label']))


from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Select features (basic)
X = df[['Monthly Charges', 'Tenure Months','Contract','Internet Service', 'Tech Support']]
X = pd.get_dummies(X, drop_first=True)
y = df['Churn Label']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model
model = RandomForestClassifier(n_estimators=200, max_depth=5, random_state=42)
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))

from sklearn.metrics import classification_report, confusion_matrix

print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))

importance = pd.Series(model.feature_importances_, index=X.columns)
print(importance.sort_values(ascending=False))


df.to_csv("churn_cleaned.csv", index=False)