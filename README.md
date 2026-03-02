# Data Science Interview Tasks

A structured data science project organized into three difficulty levels — **Basic**, **Intermediate**, and **Advanced** — each following a consistent pipeline: **EDA → Preprocessing → Modeling**.

---

## Table of Contents

- [Project Structure](#project-structure)
- [Datasets](#datasets)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [How to Run](#how-to-run)
  - [Basic Level — Iris Classification](#basic-level--iris-classification)
  - [Intermediate Level — Churn Prediction & House Price Prediction](#intermediate-level--churn-prediction--house-price-prediction)
  - [Advanced Level — Sentiment Analysis & Stock Price Prediction](#advanced-level--sentiment-analysis--stock-price-prediction)
- [Task Descriptions](#task-descriptions)
- [Models & Evaluation](#models--evaluation)

---

## Project Structure

```
├── README.md
├── iris.csv
├── Stock Prices Data Set.csv
├── Sentiment dataset.csv
├── house Prediction Data Set.csv
├── Churn Prdiction Data/
│   ├── churn-bigml-20.csv
│   └── churn-bigml-80.csv
├── Basic/
│   ├── Task1_Iris_EDA.ipynb
│   ├── Task2_Iris_Preprocessing.ipynb
│   └── Task3_Iris_Modeling.ipynb
├── Intermediate/
│   ├── Task1_Churn_EDA.ipynb
│   ├── Task1_House_Price_EDA.ipynb
│   ├── Task2_Churn_Preprocessing.ipynb
│   ├── Task2_House_Price_Preprocessing.ipynb
│   ├── Task3_Churn_Modeling.ipynb
│   └── Task3_House_Price_Modeling.ipynb
└── Advance/
    ├── Task1_Sentiment_EDA.ipynb
    ├── Task1_Stock_Price_EDA.ipynb
    ├── Task2_Sentiment_Preprocessing.ipynb
    ├── Task2_Stock_Price_Preprocessing.ipynb
    ├── Task3_Sentiment_Modeling.ipynb
    └── Task3_Stock_Price_Modeling.ipynb
```

---

## Datasets

| Dataset | Records | Features | Problem Type |
|---------|---------|----------|--------------|
| `iris.csv` | 150 | 5 (sepal/petal dimensions + species) | Multi-class Classification |
| `churn-bigml-80.csv` / `churn-bigml-20.csv` | ~3,333 | 20 (telecom features + Churn) | Binary Classification |
| `house Prediction Data Set.csv` | 506 | 14 (Boston Housing features, target: MEDV) | Regression |
| `Sentiment dataset.csv` | 733 | Text, Sentiment, Platform, Likes, etc. | NLP Text Classification |
| `Stock Prices Data Set.csv` | ~497,000 | Symbol, Date, OHLCV data | Time-Series Regression |

---

## Prerequisites

- **Python** 3.8 or higher
- **Jupyter Notebook** or **JupyterLab**

---

## Installation

1. **Clone the repository:**

   ```bash
   git clone <repository-url>
   cd Interview
   ```

2. **Create a virtual environment (recommended):**

   ```bash
   python -m venv venv
   source venv/bin/activate        # Linux/macOS
   # venv\Scripts\activate          # Windows
   ```

3. **Install the required libraries:**

   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn jupyter
   ```

---

## How to Run

Launch Jupyter Notebook from the project root:

```bash
jupyter notebook
```

Then follow the notebooks **in order** (Task 1 → Task 2 → Task 3) for each level.

---

### Basic Level — Iris Classification

| Step | Notebook | Description |
|------|----------|-------------|
| 1 | `Basic/Task1_Iris_EDA.ipynb` | Load the Iris dataset, inspect shape/types, check for nulls & duplicates, visualize distributions and correlations. |
| 2 | `Basic/Task2_Iris_Preprocessing.ipynb` | Encode the target variable, apply feature scaling with `StandardScaler`, and split data into train/test sets. |
| 3 | `Basic/Task3_Iris_Modeling.ipynb` | Train Logistic Regression, Decision Tree, Random Forest, SVM, and KNN. Compare accuracy scores and pick the best model. |

---

### Intermediate Level — Churn Prediction & House Price Prediction

#### Churn Prediction

| Step | Notebook | Description |
|------|----------|-------------|
| 1 | `Intermediate/Task1_Churn_EDA.ipynb` | Explore telecom churn data — class distribution, feature correlations, and visualizations. |
| 2 | `Intermediate/Task2_Churn_Preprocessing.ipynb` | Handle missing values, encode categorical features, scale numerical features, and perform stratified train/test split. |
| 3 | `Intermediate/Task3_Churn_Modeling.ipynb` | Train Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, and KNN with cross-validation. |

#### House Price Prediction

| Step | Notebook | Description |
|------|----------|-------------|
| 1 | `Intermediate/Task1_House_Price_EDA.ipynb` | Analyze Boston Housing data — distributions, outliers, and correlation heatmaps. |
| 2 | `Intermediate/Task2_House_Price_Preprocessing.ipynb` | Clean data, handle missing values, scale features, and split into train/test sets. |
| 3 | `Intermediate/Task3_House_Price_Modeling.ipynb` | Train Linear Regression, Ridge, Lasso, Decision Tree, Random Forest, and Gradient Boosting regressors. Evaluate with MSE, MAE, and R². |

---

### Advanced Level — Sentiment Analysis & Stock Price Prediction

#### Sentiment Analysis

| Step | Notebook | Description |
|------|----------|-------------|
| 1 | `Advance/Task1_Sentiment_EDA.ipynb` | Explore text data — sentiment distribution, word counts, and platform-wise analysis. |
| 2 | `Advance/Task2_Sentiment_Preprocessing.ipynb` | Clean text using regex, remove stopwords, and vectorize with `TfidfVectorizer` (unigrams + bigrams, 5,000 features). |
| 3 | `Advance/Task3_Sentiment_Modeling.ipynb` | Train Logistic Regression, Multinomial Naive Bayes, LinearSVC, Random Forest, and Gradient Boosting on TF-IDF features. |

#### Stock Price Prediction

| Step | Notebook | Description |
|------|----------|-------------|
| 1 | `Advance/Task1_Stock_Price_EDA.ipynb` | Analyze OHLCV data — price trends, volume patterns, and per-symbol statistics. |
| 2 | `Advance/Task2_Stock_Price_Preprocessing.ipynb` | Engineer 17 technical features (Moving Averages, RSI, MACD, lag features, volatility), handle nulls, and perform time-based train/test split. |
| 3 | `Advance/Task3_Stock_Price_Modeling.ipynb` | Train Linear Regression, Random Forest Regressor, and Gradient Boosting Regressor. Evaluate with RMSE and R². |

---

## Task Descriptions

| Task | Purpose | Key Activities |
|------|---------|----------------|
| **Task 1 — EDA** | Exploratory Data Analysis | Load data, inspect info/shape, check nulls & duplicates, plot distributions, correlation heatmaps, feature-vs-target visuals |
| **Task 2 — Preprocessing** | Data Cleaning & Feature Engineering | Handle missing values, encode categories, scale features, engineer new features (TF-IDF, technical indicators), train/test split |
| **Task 3 — Modeling** | Model Training & Evaluation | Train multiple models, compare performance metrics, generate confusion matrices & classification reports, select best model |

---

## Models & Evaluation

| Level | Models | Metrics |
|-------|--------|---------|
| **Basic** | Logistic Regression, Decision Tree, Random Forest, SVM, KNN | Accuracy, Classification Report |
| **Intermediate (Classification)** | Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, KNN | Accuracy, Cross-Validation Score, Confusion Matrix |
| **Intermediate (Regression)** | Linear Regression, Ridge, Lasso, Decision Tree, Random Forest, Gradient Boosting | MSE, MAE, R² |
| **Advanced (NLP)** | Logistic Regression, Naive Bayes, LinearSVC, Random Forest, Gradient Boosting | Accuracy, Classification Report |
| **Advanced (Time-Series)** | Linear Regression, Random Forest, Gradient Boosting | RMSE, R² |

---

## Libraries Used

- **Data Handling:** `pandas`, `numpy`
- **Visualization:** `matplotlib`, `seaborn`
- **Machine Learning:** `scikit-learn`
- **Text Processing:** `re`, `TfidfVectorizer`

---

## Author

Noman

---
