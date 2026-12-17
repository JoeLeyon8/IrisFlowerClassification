"""
Iris Flower Classification
--------------------------
Classify Iris flowers (setosa, versicolor, virginica) from their measurements
using scikit-learn.

Steps:
  1. Load and explore the dataset
  2. Split into training and test sets
  3. Compare several classification models with cross-validation
  4. Evaluate the best model on unseen test data
  5. Save the model and predict a new flower
"""

import os

import joblib
import matplotlib
matplotlib.use("Agg")  # save plots to files; remove this line to show them in a window
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             ConfusionMatrixDisplay, confusion_matrix)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42
DATA_FILE = "Iris.csv"
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------------------------------------------------------------- 1. Load data
df = pd.read_csv(DATA_FILE)
df = df.drop(columns=["Id"])  # row number, not a flower measurement

print("Dataset shape:", df.shape)
print("\nFirst 5 rows:\n", df.head())
print("\nMissing values:", int(df.isna().sum().sum()))
print("\nSamples per species:\n", df["Species"].value_counts())
print("\nSummary statistics:\n", df.describe().round(2))

# Visualise: how well do the measurements separate the species?
sns.pairplot(df, hue="Species", corner=True)
plt.savefig(f"{OUTPUT_DIR}/pairplot.png", dpi=150, bbox_inches="tight")
plt.close()

# ------------------------------------------------ 2. Features, labels, split
X = df.drop(columns=["Species"])  # the 4 measurements
y = df["Species"]                 # the label we want to predict

# stratify=y keeps the same species proportions in train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)
print(f"\nTraining samples: {len(X_train)} | Test samples: {len(X_test)}")

# ------------------------------------------------- 3. Compare several models
# Scaling matters for distance/margin based models (KNN, SVM, Logistic Regression).
models = {
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=200)),
    "K-Nearest Neighbors": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
    "SVM (RBF kernel)": make_pipeline(StandardScaler(), SVC()),
    "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE),
}

print("\n5-fold cross-validation accuracy (training data only):")
cv_results = {}
for name, model in models.items():
    scores = cross_val_score(model, X_train, y_train, cv=5)
    cv_results[name] = scores.mean()
    print(f"  {name:<22} {scores.mean():.3f} (+/- {scores.std():.3f})")

best_name = max(cv_results, key=cv_results.get)
print(f"\nBest model by cross-validation: {best_name}")

# -------------------------------------------- 4. Evaluate on unseen test data
best_model = models[best_name]
best_model.fit(X_train, y_train)
y_pred = best_model.predict(X_test)

print(f"\nTest accuracy: {accuracy_score(y_test, y_pred):.3f}")
print("\nClassification report:\n", classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred, labels=best_model.classes_)
ConfusionMatrixDisplay(cm, display_labels=best_model.classes_).plot(cmap="Blues", xticks_rotation=20)
plt.title(f"Confusion Matrix - {best_name}")
plt.savefig(f"{OUTPUT_DIR}/confusion_matrix.png", dpi=150, bbox_inches="tight")
plt.close()

# Which measurements matter most? (Random Forest only)
rf = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE).fit(X_train, y_train)
importance = pd.Series(rf.feature_importances_, index=X.columns).sort_values()
importance.plot(kind="barh", title="Feature Importance (Random Forest)")
plt.savefig(f"{OUTPUT_DIR}/feature_importance.png", dpi=150, bbox_inches="tight")
plt.close()
print("Feature importance:\n", importance.sort_values(ascending=False).round(3))

# ------------------------------------------ 5. Save model and predict new data
joblib.dump(best_model, f"{OUTPUT_DIR}/iris_model.joblib")

new_flower = pd.DataFrame([[5.9, 3.0, 5.1, 1.8]], columns=X.columns)
print("\nNew flower measurements (cm):", new_flower.values.tolist()[0])
print("Predicted species:", best_model.predict(new_flower)[0])
