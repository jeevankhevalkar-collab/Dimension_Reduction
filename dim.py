
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from sklearn.pipeline import Pipeline


# 1. Load Dataset
data = load_breast_cancer()

df = pd.DataFrame(data.data, columns=data.feature_names)
df["Target"] = data.target


# 2. Split X and Y
x = df.drop(columns="Target")
y = df["Target"]


# 3. Train Test Split
xtrain, xtest, ytrain, ytest = train_test_split(
    x, y, test_size=0.2, random_state=4, stratify=y
)


# 4. Feature Scaling
scaler = StandardScaler()

xtrain_scaled = scaler.fit_transform(xtrain)
xtest_scaled = scaler.transform(xtest)


# 5. PCA
pca = PCA(n_components=0.95)

x_train_pca = pca.fit_transform(xtrain_scaled)
x_test_pca = pca.transform(xtest_scaled)

print("Original Features:", xtrain.shape[1])
print("PCA Features:", x_train_pca.shape[1])
print("Explained Variance:", pca.explained_variance_ratio_.sum())


# 6. PCA Visualization
plt.figure(figsize=(8, 5))

plt.scatter(
    x_train_pca[:, 0],
    x_train_pca[:, 1],
    c=ytrain,
    cmap="coolwarm"
)

plt.title("PCA Visualization")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.show()


# 7. Logistic Regression
lr = LogisticRegression(max_iter=1000)

lr.fit(x_train_pca, ytrain)

lr_pred = lr.predict(x_test_pca)

lr_accuracy = accuracy_score(ytest, lr_pred)

print("\n========== LOGISTIC REGRESSION WITH PCA ==========")

print("Accuracy:", lr_accuracy)

print("\nClassification Report:")
print(classification_report(ytest, lr_pred))

print("Confusion Matrix:")
print(confusion_matrix(ytest, lr_pred))


# 8. Best Model
best_model = Pipeline([
    ("scaler", StandardScaler()),
    ("pca", PCA(n_components=0.95)),
    ("model", LogisticRegression(max_iter=1000))
])

best_model.fit(xtrain, ytrain)

best_pred = best_model.predict(xtest)

best_accuracy = accuracy_score(ytest, best_pred)

print("\n========== BEST MODEL ==========")
print("Model: Logistic Regression")
print("Technique: PCA")
print("Accuracy:", best_accuracy)


# 9. Save Best Model
joblib.dump(best_model, "best_pca_classification_model.joblib")

print("\nBest Model Saved Successfully!")
