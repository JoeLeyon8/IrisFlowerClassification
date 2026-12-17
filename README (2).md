# Iris Flower Classification

A machine learning project that classifies Iris flowers into **setosa**, **versicolor** or **virginica** from four measurements: sepal length, sepal width, petal length and petal width. Built with Python and scikit-learn.

## What the project does
1. Loads and explores the dataset (150 samples, 50 per species, no missing values)
2. Splits the data into 80% training and 20% test sets (stratified)
3. Compares five classifiers using 5-fold cross-validation:
   Logistic Regression, K-Nearest Neighbors, SVM, Decision Tree, Random Forest
4. Evaluates the best model on unseen test data (accuracy, precision, recall, F1, confusion matrix)
5. Saves the trained model and predicts the species of a new flower

## Project structure
```
IrisClassification/
├── Iris.csv                  # dataset
├── iris_classification.py    # full pipeline
├── requirements.txt
├── README.md
└── outputs/                  # created when you run the script
    ├── pairplot.png
    ├── confusion_matrix.png
    ├── feature_importance.png
    └── iris_model.joblib
```

## Run it
```bash
pip install -r requirements.txt
python iris_classification.py
```

## Results
| Model | CV accuracy |
|---|---|
| K-Nearest Neighbors | 0.967 |
| SVM (RBF) | 0.967 |
| Logistic Regression | 0.958 |
| Random Forest | 0.950 |
| Decision Tree | 0.942 |

The best model (K-Nearest Neighbors) scored **93.3% accuracy** on the 30 test samples. Setosa was classified perfectly; the few errors were between versicolor and virginica, which overlap slightly.

Petal width and petal length are the most informative features.

## Key concepts
- **Classification**: predicting a category (species) rather than a number
- **Train/test split**: testing on data the model never saw gives an honest performance estimate
- **Cross-validation**: a more stable way to compare models using only the training data
- **Confusion matrix**: shows which classes get mixed up
- **Feature scaling**: needed for distance-based models like KNN and SVM

## Dataset
Iris dataset (Fisher, 1936), 150 samples with columns `SepalLengthCm`, `SepalWidthCm`, `PetalLengthCm`, `PetalWidthCm` and `Species`.
