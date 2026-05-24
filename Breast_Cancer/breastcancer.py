import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

data = load_breast_cancer()

df = pd.DataFrame(data.data, columns=data.feature_names)

df['target'] = data.target

print("\n================ FIRST 5 ROWS ================\n")
print(df.head())

print("\n================ DATASET SHAPE ================\n")
print(df.shape)

print("\n================ MISSING VALUES ================\n")
print(df.isnull().sum())

print("\n================ DATASET INFORMATION ================\n")
print(df.info())

print("\n================ STATISTICAL SUMMARY ================\n")
print(df.describe())
plt.figure(figsize=(6, 4))
sns.countplot(x='target', data=df)
plt.title("Target Class Distribution")
plt.xlabel("Target")
plt.ylabel("Count")

plt.tight_layout()
plt.show()

important_features = [
    'mean radius',
    'mean texture',
    'mean perimeter',
    'mean area',
    'mean smoothness',
    'mean compactness',
    'worst radius',
    'worst texture',
    'worst perimeter',
    'target'
]

plt.figure(figsize=(12, 8))

sns.heatmap(
    df[important_features].corr(),
    annot=True,
    cmap='coolwarm',
    linewidths=0.5
)

plt.title("Correlation Heatmap of Important Features")

plt.xticks(rotation=45)
plt.yticks(rotation=0)

plt.tight_layout()
plt.show()

X = df.drop('target', axis=1)

# Target variable
y = df['target']



X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


model = SVC(kernel='rbf')

# Train model
model.fit(X_train, y_train)

y_pred = model.predict(X_test)


accuracy = accuracy_score(y_test, y_pred)

print("\n================ MODEL ACCURACY ================\n")
print(f"Accuracy: {accuracy * 100:.2f}%")

print("\n================ CLASSIFICATION REPORT ================\n")
print(classification_report(y_test, y_pred))


cm = confusion_matrix(y_test, y_pred)

print("\n================ CONFUSION MATRIX ================\n")
print(cm)



plt.figure(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues'
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.tight_layout()
plt.show()

print("\n================ FEATURE CORRELATION WITH TARGET ================\n")

correlation = df.corr()['target'].sort_values(ascending=False)

print(correlation)

selected_features = [
    'mean radius',
    'mean texture',
    'mean perimeter',
    'target'
]
sns.pairplot(
    df[selected_features],
    hue='target'
)

plt.show()

print("\nProgram Executed Successfully.")