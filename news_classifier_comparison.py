
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    VotingClassifier,
    StackingClassifier
)
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    ConfusionMatrixDisplay
)

from lazypredict.Supervised import LazyClassifier

csv_path = Path(__file__).resolve().parent / "data" / "news_classification.csv"
df = pd.read_csv(csv_path)

print("Dataset Shape:", df.shape)

print("\nFirst 5 Rows:")
print(df.head())

print("\nDataset Information:")
df.info()

print("\nOriginal Category Distribution:")
print(df["Category"].value_counts())

# ---------------- Data Cleaning ----------------

df["Title"] = df["Title"].astype("string").str.strip()
df["Category"] = df["Category"].astype("string").str.strip()
df["URL"] = df["URL"].astype("string").str.strip()

df = df.dropna(subset=["Title", "Category"])

df = df[
    (df["Title"] != "") &
    (df["Category"] != "")
]

df = df.drop_duplicates(subset=["URL"])
df = df.reset_index(drop=True)

print("\nCleaned Dataset Shape:", df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nCleaned Category Distribution:")
print(df["Category"].value_counts())

# ---------------- Train Test Split ----------------

X = df["Title"]
y = df["Category"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ---------------- TF-IDF Vectorization ----------------

tfidf = TfidfVectorizer(
    stop_words="english",
    max_features=5000,
    ngram_range=(1, 2)
)

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

print("\nTraining Data Shape:", X_train_tfidf.shape)
print("Testing Data Shape:", X_test_tfidf.shape)

print("\nSample TF-IDF Features:")
print(tfidf.get_feature_names_out()[:20])

# ---------------- Original Models ----------------

models = {
    "Decision Tree": DecisionTreeClassifier(
        random_state=42,
        class_weight="balanced"
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    ),

    "SVM": LinearSVC(
        class_weight="balanced",
        random_state=42
    )
}

results = {}
training_accuracies = {}
model_predictions = {}

for name, model in models.items():

    print("\nTraining:", name)

    model.fit(X_train_tfidf, y_train)

    train_predictions = model.predict(X_train_tfidf)
    predictions = model.predict(X_test_tfidf)

    train_accuracy = accuracy_score(y_train, train_predictions)
    accuracy = accuracy_score(y_test, predictions)
    f1 = f1_score(y_test, predictions, average="macro")

    training_accuracies[name] = train_accuracy
    results[name] = accuracy
    model_predictions[name] = predictions

    print("Training Accuracy:", round(train_accuracy * 100, 2), "%")
    print("Testing Accuracy:", round(accuracy * 100, 2), "%")
    print("Macro F1:", round(f1, 3))

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

    print("-" * 50)

# ---------------- GridSearchCV ----------------

print("\nStarting GridSearchCV...")

pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words="english")),
    ("svm", LinearSVC(random_state=42))
])

parameters = {
    "tfidf__max_features": [5000, 10000],
    "tfidf__ngram_range": [(1, 2), (1, 3)],
    "tfidf__sublinear_tf": [True],
    "svm__C": [0.5, 1, 2]
}

grid = GridSearchCV(
    pipeline,
    parameters,
    cv=3,
    scoring="f1_macro",
    n_jobs=-1,
    verbose=1
)

grid.fit(X_train, y_train)

print("\nBest Parameters:")
print(grid.best_params_)

print("\nBest Cross Validation Macro F1:")
print(round(grid.best_score_, 3))

best_grid_model = grid.best_estimator_

grid_train_predictions = best_grid_model.predict(X_train)
grid_predictions = best_grid_model.predict(X_test)

grid_train_accuracy = accuracy_score(y_train, grid_train_predictions)
grid_accuracy = accuracy_score(y_test, grid_predictions)
grid_f1 = f1_score(y_test, grid_predictions, average="macro")

training_accuracies["Tuned SVM"] = grid_train_accuracy
results["Tuned SVM"] = grid_accuracy
model_predictions["Tuned SVM"] = grid_predictions

print("\nTuned SVM Training Accuracy:", round(grid_train_accuracy * 100, 2), "%")
print("Tuned SVM Testing Accuracy:", round(grid_accuracy * 100, 2), "%")
print("Tuned SVM Macro F1:", round(grid_f1, 3))

print("\nTuned SVM Classification Report:")
print(classification_report(
    y_test,
    grid_predictions,
    zero_division=0
))


# ---------------- LazyPredict ----------------

print("\nStarting LazyPredict...")

svd = TruncatedSVD(
    n_components=300,
    random_state=42
)

X_train_lazy = svd.fit_transform(X_train_tfidf)
X_test_lazy = svd.transform(X_test_tfidf)
lazy_feature_names = [
    f"feature_{index}" for index in range(X_train_lazy.shape[1])
]
X_train_lazy = pd.DataFrame(X_train_lazy, columns=lazy_feature_names)
X_test_lazy = pd.DataFrame(X_test_lazy, columns=lazy_feature_names)

lazy = LazyClassifier(
    verbose=0,
    ignore_warnings=True,
    custom_metric=None
)

lazy_models, lazy_predictions = lazy.fit(
    X_train_lazy,
    X_test_lazy,
    y_train,
    y_test
)

lazy_training_accuracies = {
    name: accuracy_score(y_train, model.predict(X_train_lazy))
    for name, model in lazy.models.items()
}
lazy_models = lazy_models.rename(columns={"Accuracy": "Testing Accuracy"})
lazy_models["Training Accuracy"] = pd.Series(lazy_training_accuracies)
lazy_models[["Training Accuracy", "Testing Accuracy"]] *= 100

print("\nLazyPredict Results:")
print(lazy_models)

if "LinearSVC" in lazy_models.index:

    lazy_train_accuracy = lazy_training_accuracies["LinearSVC"]
    lazy_accuracy = lazy_models.loc["LinearSVC", "Testing Accuracy"] / 100

    training_accuracies["LazyPredict LinearSVC"] = lazy_train_accuracy
    results["LazyPredict LinearSVC"] = lazy_accuracy

    print(
        "\nLazyPredict LinearSVC Training Accuracy:",
        round(lazy_train_accuracy * 100, 2),
        "%"
    )
    print(
        "LazyPredict LinearSVC Testing Accuracy:",
        round(lazy_accuracy * 100, 2),
        "%"
    )

# ---------------- Ensemble Models ----------------

base_models = [
    (
        "svm",
        LinearSVC(
            class_weight="balanced",
            random_state=42
        )
    ),

    (
        "logistic",
        LogisticRegression(
            max_iter=2000,
            class_weight="balanced"
        )
    ),

    (
        "ridge",
        RidgeClassifier(
            class_weight="balanced"
        )
    )
]

ensemble_models = {
    "Voting Classifier": VotingClassifier(
        estimators=base_models,
        voting="hard",
        n_jobs=-1
    ),

    "Stacking Classifier": StackingClassifier(
        estimators=base_models,
        final_estimator=LogisticRegression(max_iter=2000),
        cv=3,
        n_jobs=-1
    )
}

ensemble_results = {}

for name, model in ensemble_models.items():

    print("\nTraining:", name)

    model.fit(X_train_tfidf, y_train)

    train_predictions = model.predict(X_train_tfidf)
    predictions = model.predict(X_test_tfidf)

    train_accuracy = accuracy_score(y_train, train_predictions)
    accuracy = accuracy_score(y_test, predictions)
    f1 = f1_score(y_test, predictions, average="macro")

    training_accuracies[name] = train_accuracy
    ensemble_results[name] = accuracy
    results[name] = accuracy
    model_predictions[name] = predictions

    print("Training Accuracy:", round(train_accuracy * 100, 2), "%")
    print("Testing Accuracy:", round(accuracy * 100, 2), "%")
    print("Macro F1:", round(f1, 3))

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

# ---------------- Complete Model Comparison ----------------

print("\nFINAL MODEL COMPARISON")

for name, accuracy in sorted(
    results.items(),
    key=lambda item: item[1],
    reverse=True
):
    train_accuracy = training_accuracies[name]
    print(
        f"{name}: Training Accuracy: {train_accuracy * 100:.2f}% | "
        f"Testing Accuracy: {accuracy * 100:.2f}%"
    )


plt.figure(figsize=(12, 6))

sns.barplot(
    x=list(results.keys()),
    y=[value * 100 for value in results.values()]
)

plt.title("Complete Model Accuracy Comparison")
plt.ylabel("Accuracy (%)")
plt.xlabel("Machine Learning Models")
plt.xticks(rotation=30, ha="right")
plt.ylim(0, 100)
plt.tight_layout()
plt.show()

# ---------------- SVM Confusion Matrix ----------------

ConfusionMatrixDisplay.from_predictions(
    y_test,
    model_predictions["SVM"],
    cmap="Blues",
    xticks_rotation=45
)

plt.title("Original SVM Confusion Matrix")
plt.tight_layout()
plt.show()

# ---------------- Tuned SVM Confusion Matrix ----------------

ConfusionMatrixDisplay.from_predictions(
    y_test,
    model_predictions["Tuned SVM"],
    cmap="Blues",
    xticks_rotation=45
)

plt.title("Tuned SVM Confusion Matrix")
plt.tight_layout()
plt.show()

# ---------------- Stacking Confusion Matrix ----------------

ConfusionMatrixDisplay.from_predictions(
    y_test,
    model_predictions["Stacking Classifier"],
    cmap="Blues",
    xticks_rotation=45
)

plt.title("Stacking Classifier Confusion Matrix")
plt.tight_layout()
plt.show()

# ---------------- Final Result ----------------

best_experiment = max(results, key=results.get)

# print("\n" + "=" * 50)
print("BEST PERFORMING EXPERIMENT:", best_experiment)
print("BEST ACCURACY:", round(results[best_experiment] * 100, 2), "%")
print("=" * 50)
