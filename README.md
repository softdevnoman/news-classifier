# News Classifier

A Python machine-learning project that predicts the category of a news article using **only its title**. The final model combines a TF-IDF ensemble with pretrained text embeddings and a Support Vector Machine.

On the included dataset, the final blended model achieved:

- **Accuracy:** 71.9%
- **Macro-F1:** 0.687

Macro-F1 is the main metric because the categories are imbalanced. It gives every category equal importance instead of allowing the largest categories to dominate the score.

## Categories

The model predicts one of six categories:

- Business
- Energy
- Health
- Markets
- Politics
- Technology

## Dataset

The main dataset is stored at:

```text
data/news_classification.csv
```

It contains **5,000 rows** and three columns:

| Column | Description |
| --- | --- |
| `URL` | Original article URL |
| `Title` | News headline used as the model input |
| `Category` | Correct category label |

The URL is **never used as a model feature**. Only the article title is used for prediction.

Original category distribution:

| Category | Articles |
| --- | ---: |
| Business | 1,896 |
| Markets | 1,518 |
| Politics | 862 |
| Technology | 452 |
| Health | 144 |
| Energy | 127 |
| Missing category | 1 |

The final script removes the row with a missing category, removes titles that appear with conflicting categories, and removes duplicate titles. This leaves **4,471 unique, consistently labelled titles** for training and testing.

The `data/source-copies` folder contains two additional copies of the same dataset. The scripts do not use those copies.

## Final model

The final model is implemented in:

```text
news_title_classifier.py
```

It combines two different views of the same headline.

### A. TF-IDF ensemble

This part converts titles into word and character TF-IDF features:

- Word unigrams and bigrams
- Character 3-grams to 5-grams
- Sublinear TF scaling

Those features are passed to three classifiers:

- Complement Naive Bayes
- Logistic Regression
- Calibrated Linear SVM

Complement Naive Bayes receives double weight in the ensemble probability average.

### B. Pretrained embeddings + SVM

This part uses the pretrained `BAAI/bge-small-en-v1.5` embedding model through FastEmbed. Embeddings represent the meaning of a headline, so words with similar meanings can be close together even when the exact wording was not seen during training.

The embeddings are classified with a calibrated Linear SVM.

### Class-imbalance handling

Both parts use square-root class weights. This gives smaller categories such as Energy and Health more influence without applying the full strength of balanced class weights.

### Final blend

The two model probabilities are averaged equally:

```text
Final prediction = 50% TF-IDF ensemble + 50% embeddings model
```

## Results

The final script uses a stratified 75/25 train-test split with `random_state=42`. The test set contains 1,118 headlines.

| Model | Accuracy | Macro-F1 |
| --- | ---: | ---: |
| TF-IDF ensemble | 0.673 | 0.629 |
| Pretrained embeddings + SVM | 0.692 | 0.666 |
| **50/50 blend** | **0.719** | **0.687** |

Final blended model performance by category:

| Category | Precision | Recall | F1-score | Test support |
| --- | ---: | ---: | ---: | ---: |
| Business | 0.704 | 0.721 | 0.712 | 419 |
| Energy | 0.486 | 0.586 | 0.531 | 29 |
| Health | 0.700 | 0.656 | 0.677 | 32 |
| Markets | 0.714 | 0.704 | 0.709 | 341 |
| Politics | 0.812 | 0.792 | 0.802 | 202 |
| Technology | 0.703 | 0.674 | 0.688 | 95 |

Politics is the easiest category for the model to identify. Energy is the hardest, partly because it has far fewer training examples and its headlines can overlap with Business and Markets.

## Other experiments

The repository also contains the experiments used to explore the problem before building the final model.

### `news_classifier_experiment.py`

The main experiment script. It:

- Cleans titles, categories, and URLs
- Removes missing and duplicate records
- Uses an 80/20 stratified train-test split
- Converts titles to TF-IDF features
- Trains Decision Tree, Random Forest, and Linear SVM models
- Tunes an SVM with GridSearchCV
- Reduces TF-IDF features with Truncated SVD and evaluates models with LazyPredict
- Trains Voting and Stacking ensembles using SVM, Logistic Regression, and Ridge Classifier
- Compares accuracy and macro-F1
- Displays model-comparison charts and confusion matrices
- Selects the overall winner using macro-F1

### `news_classifier_comparison.py`

An earlier comparison script covering similar models and experiments. It reports training and testing accuracy, compares the models visually, displays confusion matrices, and selects its best experiment by testing accuracy.

### `news_classifier_experiments.ipynb`

An exploratory Jupyter notebook that:

- Loads and inspects the dataset
- Cleans and deduplicates headlines
- Creates TF-IDF features
- Trains a balanced Logistic Regression baseline
- Prints a classification report and confusion matrix
- Uses SVD and LazyPredict to compare additional classifiers

The notebook baseline achieved approximately **62.0% accuracy** and **0.570 macro-F1** on its test split.

## Setup

Clone the repository and enter the project folder:

```bash
git clone https://github.com/softdevnoman/news-classifier.git
cd news-classifier
```

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install the required packages:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn lazypredict fastembed
```

To run the notebook, also install Jupyter:

```bash
pip install jupyter
```

The first run of the final model downloads the pretrained `BAAI/bge-small-en-v1.5` embedding model, so an internet connection is required for that download.

## Usage

Run the final blended classifier:

```bash
python news_title_classifier.py
```

Run the main experiment script:

```bash
python news_classifier_experiment.py
```

Run the earlier comparison script:

```bash
python news_classifier_comparison.py
```

Open the exploratory notebook:

```bash
jupyter notebook news_classifier_experiments.ipynb
```

The experiment scripts can take longer to run because they train many models, perform GridSearchCV, run LazyPredict, and display charts.

## Project structure

```text
news-classifier/
├── data/
│   ├── news_classification.csv
│   └── source-copies/
│       ├── news_classification_labels.csv
│       └── news_classification_newmodel.csv
├── news_title_classifier.py
├── news_classifier_experiment.py
├── news_classifier_comparison.py
└── news_classifier_experiments.ipynb
```

## Important notes and limitations

- The model uses only the headline. It does not read the article body or use the URL.
- Headlines are short and can be ambiguous, especially when Business, Markets, Energy, and Technology topics overlap.
- The dataset is imbalanced, with many more Business and Markets examples than Health and Energy examples.
- The final model uses a pretrained embedding model, which brings in external language knowledge. If pretrained models are not allowed for a particular assignment or use case, the TF-IDF ensemble alone is the pure scikit-learn alternative, with 0.673 accuracy and 0.629 macro-F1 on the same final split.
- The scripts train and evaluate models but do not save a trained model file.
- There is currently no command-line prediction tool, API, or web interface for classifying a new headline.
- The two files in `data/source-copies` are duplicates of the main dataset and increase the repository size without being used by the scripts.
- Future improvements could include saving the trained pipeline, adding a prediction CLI or API, collecting more Health and Energy examples, testing larger embedding models, and evaluating the classifier on newer headlines from different sources.
