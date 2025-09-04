import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

# Load dataset with tolerant parsing
df = pd.read_csv(
    "vehicles.csv",
    on_bad_lines='skip',   # Skip problematic rows
    quotechar='"',
    escapechar='\\',
    engine='python'        # More forgiving parser
)

# Select relevant columns
cols = ['price', 'year', 'manufacturer', 'model', 'condition',
        'cylinders', 'fuel', 'odometer', 'title_status',
        'transmission', 'drive', 'type']
df = df[cols]

# Clean 'cylinders'
df['cylinders'] = df['cylinders'].str.extract(r'(\d+)')
df['cylinders'] = pd.to_numeric(df['cylinders'], errors='coerce')

# Drop missing values
df.dropna(subset=cols, inplace=True)

# Encode categorical columns
categorical_cols = df.select_dtypes(include='object').columns.tolist()
le = LabelEncoder()
for col in categorical_cols:
    df[col] = le.fit_transform(df[col].astype(str))

# Create binary target: expensive if price > median
df['is_expensive'] = (df['price'] > df['price'].median()).astype(int)

# Features & target
X = df.drop(['price', 'is_expensive'], axis=1)
y = df['is_expensive']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# AdaBoost Classifier
base_estimator = DecisionTreeClassifier(max_depth=1)
clf = AdaBoostClassifier(estimator=base_estimator, n_estimators=100, learning_rate=1.0, random_state=42)
clf.fit(X_train_scaled, y_train)
y_pred = clf.predict(X_test_scaled)

# Accuracy
acc = accuracy_score(y_test, y_pred)
print(f"AdaBoost Accuracy: {acc:.4f}")

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Cheap', 'Expensive'])
disp.plot(cmap='Blues')
plt.title("Confusion Matrix - AdaBoost")
plt.show()

# Feature importance
importances = clf.feature_importances_
feature_names = X.columns
plt.figure(figsize=(10,5))
sns.barplot(x=importances, y=feature_names)
plt.title("AdaBoost Feature Importances")
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.show()
