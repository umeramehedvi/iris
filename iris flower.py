import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import pickle

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier

# ✅ Load Dataset
iris = load_iris()
X = iris.data
y = iris.target

# ✅ Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# ✅ Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ✅ Models
models = {
    "Logistic Regression": LogisticRegression(max_iter=200),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42)
}

results = {}

# ✅ Training + Testing all models
for name, model in models.items():
    if name == "Random Forest":
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
    else:
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)

    acc = accuracy_score(y_test, y_pred)
    results[name] = acc
    print(f"\n✅ {name} Accuracy = {acc*100:.2f}%")

# ✅ Accuracy Comparison Plot
plt.figure(figsize=(8,5))
plt.bar(results.keys(), [v*100 for v in results.values()])
plt.ylabel("Accuracy (%)")
plt.title("Model Comparison - Iris Classification")
plt.xticks(rotation=20)
plt.show()

# ✅ Best Model Selection
best_model_name = max(results, key=results.get)
best_model = models[best_model_name]

print("\n🔥 BEST MODEL IS:", best_model_name)
print("✅ Best Accuracy:", results[best_model_name]*100, "%")

# ✅ Final Train best model on full training set
if best_model_name == "Random Forest":
    best_model.fit(X_train, y_train)
    final_pred = best_model.predict(X_test)
else:
    best_model.fit(X_train_scaled, y_train)
    final_pred = best_model.predict(X_test_scaled)

# ✅ Classification report
print("\n✅ Classification Report:\n")
print(classification_report(y_test, final_pred, target_names=iris.target_names))

# ✅ Confusion Matrix
cm = confusion_matrix(y_test, final_pred)
plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=iris.target_names,
            yticklabels=iris.target_names)
plt.title(f"Confusion Matrix ({best_model_name})")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# ✅ Save model + scaler
with open("iris_model.pkl", "wb") as f:
    pickle.dump(best_model, f)

with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

print("\n✅ Model saved as iris_model.pkl")
print("✅ Scaler saved as scaler.pkl")


# ✅ Prediction Function
def predict_iris(sl, sw, pl, pw):
    sample = np.array([[sl, sw, pl, pw]])

    # If best model needs scaling
    if best_model_name == "Random Forest":
        pred = best_model.predict(sample)
    else:
        sample_scaled = scaler.transform(sample)
        pred = best_model.predict(sample_scaled)

    return iris.target_names[pred[0]]


print("\n✅ TEST PREDICTION DEMO")
print("Input: 5.1, 3.5, 1.4, 0.2")
print("Predicted:", predict_iris(5.1, 3.5, 1.4, 0.2))
