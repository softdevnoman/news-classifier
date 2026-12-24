
from pathlib import Path

import pandas as pd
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


# ==========================================================
# 1. LOAD DATASET
# ==========================================================

csv_path = Path(__file__).resolve().parent / "data" / "news_classification.csv"

df = pd.read_csv(csv_path)

print("\n" + "=" * 70)
print("NEWS CLASSIFICATION - MASTER EXPERIMENT")
print("=" * 70)

print("\nDataset Shape:", df.shape)

print("\nFirst 5 Rows:")
print(df.head())

print("\nDataset Information:")
df.info()

print("\nOriginal Category Distribution:")
print(df["Category"].value_counts())


# ==========================================================
# 2. DATA CLEANING
# ==========================================================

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


# ==========================================================
# 3. TRAIN TEST SPLIT
# ==========================================================

X = df["Title"]
y = df["Category"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Samples:", len(X_train))
print("Testing Samples:", len(X_test))


# ==========================================================
# 4. TF-IDF VECTORIZATION
# ==========================================================

tfidf = TfidfVectorizer(
    stop_words="english",
    max_features=5000,
    ngram_range=(1, 2)
)

X_train_tfidf = tfidf.fit_transform(X_train)

X_test_tfidf = tfidf.transform(X_test)

print("\nTraining TF-IDF Shape:", X_train_tfidf.shape)
print("Testing TF-IDF Shape:", X_test_tfidf.shape)

print("\nSample TF-IDF Features:")
print(tfidf.get_feature_names_out()[:20])


# ==========================================================
# 5. RESULT STORAGE
# ==========================================================

results = []

model_predictions = {}

fitted_models = {}


def evaluate_model(name, predictions):

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Macro F1": macro_f1
    })

    model_predictions[name] = predictions

    print("\nModel:", name)
    print("Accuracy:", round(accuracy * 100, 2), "%")
    print("Macro F1:", round(macro_f1, 4))

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )


# ==========================================================
# 6. ORIGINAL MACHINE LEARNING MODELS
# ==========================================================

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


print("\n" + "=" * 70)
print("EXPERIMENT 1: ORIGINAL MODELS")
print("=" * 70)

for name, model in models.items():

    print("\nTraining:", name)

    model.fit(X_train_tfidf, y_train)

    predictions = model.predict(X_test_tfidf)

    fitted_models[name] = model

    evaluate_model(name, predictions)


# ==========================================================
# 7. GRID SEARCH CV - TUNED SVM
# ==========================================================

print("\n" + "=" * 70)
print("EXPERIMENT 2: GRID SEARCH CV")
print("=" * 70)

pipeline = Pipeline([

    ("tfidf", TfidfVectorizer(
        stop_words="english"
    )),

    ("svm", LinearSVC(
        random_state=42
    ))
])


parameters = {

    "tfidf__max_features": [5000, 10000],

    "tfidf__ngram_range": [
        (1, 2),
        (1, 3)
    ],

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

print("\nStarting GridSearchCV...")

grid.fit(X_train, y_train)

print("\nBest Parameters:")
print(grid.best_params_)

print("\nBest Cross Validation Macro F1:")
print(round(grid.best_score_, 4))

best_grid_model = grid.best_estimator_

grid_predictions = best_grid_model.predict(X_test)

fitted_models["Tuned SVM"] = best_grid_model

evaluate_model(
    "Tuned SVM",
    grid_predictions
)


# ==========================================================
# 8. LAZYPREDICT
# ==========================================================

print("\n" + "=" * 70)
print("EXPERIMENT 3: LAZYPREDICT")
print("=" * 70)

print("\nApplying Truncated SVD...")

svd = TruncatedSVD(
    n_components=300,
    random_state=42
)

X_train_lazy = svd.fit_transform(X_train_tfidf)

X_test_lazy = svd.transform(X_test_tfidf)

print("Reduced Training Shape:", X_train_lazy.shape)
print("Reduced Testing Shape:", X_test_lazy.shape)

print("\nStarting LazyPredict...")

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

print("\nLazyPredict Results:")
print(lazy_models)

print("\nEvaluating LazyPredict Models:")

# Evaluate each LazyPredict model using the same
# accuracy and macro F1 metrics as other experiments.

if isinstance(lazy_predictions, pd.DataFrame):

    for lazy_name in lazy_predictions.columns:

        predictions = lazy_predictions[lazy_name].to_numpy()

        evaluate_model(
            "LazyPredict - " + str(lazy_name),
            predictions
        )

else:

    print("LazyPredict did not return prediction columns.")


# ==========================================================
# 9. ENSEMBLE LEARNING
# ==========================================================

print("\n" + "=" * 70)
print("EXPERIMENT 4: ENSEMBLE LEARNING")
print("=" * 70)


# ----------------------------------------------------------
# BASE MODELS
# ----------------------------------------------------------

base_models = [

    (
        "SVM",
        LinearSVC(
            class_weight="balanced",
            random_state=42
        )
    ),

    (
        "Logistic Regression",
        LogisticRegression(
            max_iter=2000,
            class_weight="balanced"
        )
    ),

    (
        "Ridge Classifier",
        RidgeClassifier(
            class_weight="balanced"
        )
    )
]


print("\nBASE MODELS USED IN ENSEMBLING:")

for name, model in base_models:

    print(" -", name)


# ----------------------------------------------------------
# ENSEMBLE MODEL 1: VOTING CLASSIFIER
# ----------------------------------------------------------

print("\n" + "-" * 70)
print("ENSEMBLE 1: VOTING CLASSIFIER")
print("-" * 70)

print("\nCombining predictions from:")

print("1. SVM")
print("2. Logistic Regression")
print("3. Ridge Classifier")

print("\nVoting Method: HARD VOTING")

voting_model = VotingClassifier(
    estimators=base_models,
    voting="hard",
    n_jobs=-1
)

print("\nTraining Voting Classifier...")

voting_model.fit(
    X_train_tfidf,
    y_train
)

# Get individual base-model predictions
voting_base_predictions = {}

for name, fitted_model in zip(
    ["SVM", "Logistic Regression", "Ridge Classifier"],
    voting_model.estimators_
):

    voting_base_predictions[name] = fitted_model.predict(
        X_test_tfidf
    )


# Get final combined voting predictions
voting_predictions = voting_model.predict(
    X_test_tfidf
)

fitted_models["Voting Classifier"] = voting_model

print("\nVOTING CLASSIFIER - FINAL EVALUATION")

evaluate_model(
    "Voting Classifier",
    voting_predictions
)


# ----------------------------------------------------------
# ENSEMBLE MODEL 2: STACKING CLASSIFIER
# ----------------------------------------------------------

print("\n" + "-" * 70)
print("ENSEMBLE 2: STACKING CLASSIFIER")
print("-" * 70)

print("\nBASE MODELS:")

print("1. SVM")
print("2. Logistic Regression")
print("3. Ridge Classifier")

print("\nMETA MODEL: Logistic Regression")

print("Cross Validation Folds: 3")

stacking_model = StackingClassifier(

    estimators=base_models,

    final_estimator=LogisticRegression(
        max_iter=2000
    ),

    cv=3,

    n_jobs=-1
)

print("\nTraining Stacking Classifier...")

stacking_model.fit(
    X_train_tfidf,
    y_train
)


# Get individual base-model predictions
stacking_base_predictions = {}

for name in [
    "SVM",
    "Logistic Regression",
    "Ridge Classifier"
]:

    fitted_model = stacking_model.named_estimators_[name]

    stacking_base_predictions[name] = fitted_model.predict(
        X_test_tfidf
    )


# Get final stacking predictions
stacking_predictions = stacking_model.predict(
    X_test_tfidf
)

fitted_models["Stacking Classifier"] = stacking_model

print("\nSTACKING CLASSIFIER - FINAL EVALUATION")

evaluate_model(
    "Stacking Classifier",
    stacking_predictions
)


# ==========================================================
# 10. SHOW ACTUAL ENSEMBLE PREDICTIONS
# ==========================================================

print("\n" + "=" * 70)
print("ENSEMBLE PREDICTION COMPARISON")
print("=" * 70)

print("\nShowing first 10 test headlines.")

sample_count = min(10, len(X_test))

sample_indices = range(sample_count)

for i in sample_indices:

    headline = X_test.iloc[i]

    actual = y_test.iloc[i]

    print("\n" + "-" * 70)

    print("HEADLINE:", headline)

    print("ACTUAL CATEGORY:", actual)

    print("\nVOTING CLASSIFIER:")

    print(
        "SVM Prediction:",
        voting_base_predictions["SVM"][i]
    )

    print(
        "Logistic Regression Prediction:",
        voting_base_predictions["Logistic Regression"][i]
    )

    print(
        "Ridge Prediction:",
        voting_base_predictions["Ridge Classifier"][i]
    )

    print(
        "FINAL VOTING PREDICTION:",
        voting_predictions[i]
    )

    print("\nSTACKING CLASSIFIER:")

    print(
        "SVM Prediction:",
        stacking_base_predictions["SVM"][i]
    )

    print(
        "Logistic Regression Prediction:",
        stacking_base_predictions["Logistic Regression"][i]
    )

    print(
        "Ridge Prediction:",
        stacking_base_predictions["Ridge Classifier"][i]
    )

    print(
        "FINAL STACKING PREDICTION:",
        stacking_predictions[i]
    )


# ==========================================================
# 11. ENSEMBLE PERFORMANCE COMPARISON
# ==========================================================

print("\n" + "=" * 70)
print("ENSEMBLE PERFORMANCE COMPARISON")
print("=" * 70)

ensemble_df = pd.DataFrame([
    result for result in results
    if result["Model"] in [
        "Voting Classifier",
        "Stacking Classifier"
    ]
])

print(
    ensemble_df.to_string(
        index=False,
        formatters={
            "Accuracy": "{:.4f}".format,
            "Macro F1": "{:.4f}".format
        }
    )
)


# ==========================================================
# 12. COMPLETE MODEL COMPARISON
# ==========================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Macro F1",
    ascending=False
).reset_index(drop=True)

print("\n" + "=" * 70)
print("COMPLETE MODEL PERFORMANCE COMPARISON")
print("=" * 70)

print(
    results_df.to_string(
        index=False,
        formatters={
            "Accuracy": "{:.4f}".format,
            "Macro F1": "{:.4f}".format
        }
    )
)


# ==========================================================
# 13. BEST MODEL IDENTIFICATION
# ==========================================================

best_result = results_df.iloc[0]

best_model_name = best_result["Model"]

best_accuracy = best_result["Accuracy"]

best_f1 = best_result["Macro F1"]

print("\n" + "=" * 70)
print("OVERALL WINNER")
print("=" * 70)

print("\nBest Performing Model:", best_model_name)

print("Best Accuracy:", round(best_accuracy * 100, 2), "%")

print("Best Macro F1:", round(best_f1, 4))

print("\nWinner selected using Macro F1.")

print("=" * 70)


# ==========================================================
# 14. ACCURACY COMPARISON CHART
# ==========================================================

plt.figure(figsize=(14, 7))

sns.barplot(
    data=results_df,
    x="Model",
    y="Accuracy"
)

plt.title("Complete Model Accuracy Comparison")

plt.ylabel("Accuracy")

plt.xlabel("Machine Learning Models")

plt.ylim(0, 1)

plt.xticks(rotation=75, ha="right")

plt.tight_layout()

plt.show()


# ==========================================================
# 15. ACCURACY VS MACRO F1 CHART
# ==========================================================

results_melted = results_df.melt(
    id_vars="Model",
    value_vars=["Accuracy", "Macro F1"],
    var_name="Metric",
    value_name="Score"
)

plt.figure(figsize=(14, 7))

sns.barplot(
    data=results_melted,
    x="Model",
    y="Score",
    hue="Metric"
)

plt.title("Accuracy vs Macro F1 Comparison")

plt.ylabel("Score")

plt.xlabel("Machine Learning Models")

plt.ylim(0, 1)

plt.xticks(rotation=75, ha="right")

plt.tight_layout()

plt.show()


# ==========================================================
# 16. CONFUSION MATRICES
# ==========================================================

confusion_models = {

    "Original SVM": model_predictions["SVM"],

    "Tuned SVM": model_predictions["Tuned SVM"],

    "Voting Classifier": voting_predictions,

    "Stacking Classifier": stacking_predictions
}

for name, predictions in confusion_models.items():

    print("\nDisplaying Confusion Matrix:", name)

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        predictions,
        cmap="Blues",
        xticks_rotation=45
    )

    plt.title(name + " Confusion Matrix")

    plt.tight_layout()

    plt.show()


# ==========================================================
# 17. FINAL EXPERIMENT SUMMARY
# ==========================================================

print("\n" + "=" * 70)
print("MASTER EXPERIMENT COMPLETED")
print("=" * 70)

print("\nTotal Evaluated Models:", len(results_df))

print("\nOVERALL WINNER:", best_model_name)

print("Accuracy:", round(best_accuracy * 100, 2), "%")

print("Macro F1:", round(best_f1, 4))

print("\nENSEMBLE MODELS:")

print(
    "Voting Classifier Accuracy:",
    round(
        accuracy_score(y_test, voting_predictions) * 100,
        2
    ),
    "%"
)

print(
    "Voting Classifier Macro F1:",
    round(
        f1_score(
            y_test,
            voting_predictions,
            average="macro"
        ),
        4
    )
)

print(
    "Stacking Classifier Accuracy:",
    round(
        accuracy_score(y_test, stacking_predictions) * 100,
        2
    ),
    "%"
)

print(
    "Stacking Classifier Macro F1:",
    round(
        f1_score(
            y_test,
            stacking_predictions,
            average="macro"
        ),
        4
    )
)

print("\nNo model files were saved.")

print("All numerical results were printed in the terminal.")

print("=" * 70)
