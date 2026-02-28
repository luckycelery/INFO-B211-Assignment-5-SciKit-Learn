# Breast Cancer Classification Model Comparison  
*A Machine Learning Evaluation Project*
---
# Best Performing Model: Linear SVC (Support Vector Classifier)

The strongest overall model in this project is the **Linear SVC**, which outperformed all other Random Forest, RBF‑SVC, and KNN variants across nearly every evaluation metric. It achieved the **highest accuracy (0.982)** and the **highest F1‑score (0.987)** of all models tested. Most importantly, it reached a **perfect recall score of 1.00**, meaning it correctly identified *every* malignant case in the test set. This is especially valuable in medical‑diagnostic contexts where false negatives carry significant risk. Its precision (0.974) remained high as well, showing that it rarely misclassified benign cases as malignant. This combination of perfect recall and strong precision gives the Linear SVC the most balanced and reliable performance profile.

---

## Model Performance Summary

| Model | Variant | Accuracy | Precision | Recall | F1 |
|-------|---------|----------|-----------|--------|------|
| **SVC** | **Linear** | **0.982456** | **0.974026** | **1.000000** | **0.986842** |
| RandomForest | Default | 0.956140 | 0.972973 | 0.960000 | 0.966443 |
| RandomForest | 200 Trees | 0.956140 | 0.972973 | 0.960000 | 0.966443 |
| RandomForest | Entropy | 0.956140 | 0.972973 | 0.960000 | 0.966443 |
| SVC | RBF | 0.947368 | 0.936709 | 0.986667 | 0.961039 |
| SVC | High C | 0.912281 | 0.911392 | 0.960000 | 0.935065 |
| KNN | k=5 | 0.912281 | 0.922078 | 0.946667 | 0.934211 |
| KNN | k=10 | 0.929825 | 0.958904 | 0.933333 | 0.945946 |
| KNN | Distance Weight | 0.921053 | 0.923077 | 0.960000 | 0.941176 |

**Why Linear SVC Wins:**  
- Highest accuracy and F1‑score  
- Perfect recall (no false negatives)  
- Strong precision  
- Performs exceptionally well on high‑dimensional datasets like breast cancer features  
- More stable than RBF SVC and more accurate than all Random Forest and KNN variants  

---
## Project Overview  
This project builds, trains, and evaluates three machine learning classification models using the **Breast Cancer Wisconsin Diagnostic Dataset** from `sklearn`. The goal is to compare several model families—**Random Forest**, **Support Vector Classifier (SVC)**, and **K‑Nearest Neighbors (KNN)**—across different hyperparameter variations to determine which performs best on this dataset.

All models are evaluated using consistent metrics: **Accuracy**, **Precision**, **Recall**, and **F1‑Score**. Results are saved to a CSV file (`model_comparison_full.csv`) for external review.

---

## Project Purpose  
The purpose of this project is to:

- Explore how different machine learning algorithms perform on the same dataset for classification
- Compare model variants to understand how hyperparameters influence performance.  
- Build a reproducible evaluation pipeline using modular functions.  
- Produce a clean, interpretable results table for analysis or reporting.

This project demonstrates practical model experimentation, structured evaluation, and clear documentation—skills essential for applied machine learning.

---

# Program Structure and Design

The program is organized into four major components:

1. **Evaluation Function**  
2. **Random Forest Model Variants**  
3. **SVC Model Variants**  
4. **KNN Model Variants**  
5. **Main Execution Block**

Each model family has its own set of functions, and each function returns a dictionary of evaluation metrics. This modular design ensures clarity, reusability, and easy expansion.

---

# Function Documentation

Below is a full explanation of each function and its attributes.

---

## Evaluation Function

### `evaluate_model(model, X_test, y_test)`
**Purpose:**  
Generate predictions using a trained model and compute evaluation metrics.

**Inputs:**  
- `model` — a trained ML model  
- `X_test` — test feature data  
- `y_test` — true labels  

**Behavior:**  
- Calls `model.predict()`  
- Computes Accuracy, Precision, Recall, and F1  

**Output:**  
A dictionary containing the four evaluation metrics.

**Limitations:**  
- Assumes binary classification  
- Uses default averaging for metrics (binary mode)

---

# Random Forest Variants

### `rf_default(...)`
Random Forest with default hyperparameters (except `random_state=50`).

### `rf_more_trees(...)`
Random Forest with **200 trees**, improving stability at the cost of computaation time.

### `rf_entropy(...)`
Random Forest using **entropy** instead of Gini impurity for splits.

**Shared Inputs:**  
- `X_train`, `X_test`, `y_train`, `y_test`  

**Shared Behavior:**  
- Fit model on training data  
- Return evaluation metrics via `evaluate_model()`  

**Limitations:**  
- No tuning of depth, min samples, or other hyperparameters  
- May underperform compared to further optimized forests

---

# ⚙️ Support Vector Classifier Variants

### `svc_linear(...)`
Linear SVM — best for high‑dimensional, linearly separable data.

### `svc_rbf(...)`
SVM with RBF kernel — captures nonlinear relationships.

### `svc_high_c(...)`
RBF SVM with **C=10**, reducing regularization and fitting more tightly to training data.

**Shared Inputs:**  
- Kernel type (`linear` or `rbf`)  
- Regularization parameter `C`  
- `random_state=50`  

**Shared Behavior:**  
- Fit model  
- Evaluate using `evaluate_model()`  

**Limitations:**  
- SVC can be slow on large datasets  
- High C values risk overfitting  
- No scaling applied (dataset happens to work well without it)

---

# K‑Nearest Neighbors Variants

### `knn_5(...)`
KNN with 5 neighbors (default Euclidean distance)

### `knn_10(...)`
KNN with 10 neighbors — smoother decision boundary.

### `knn_distance(...)`
KNN with distance weighting — closer neighbors have more influence.

**Shared Inputs:**  
- `n_neighbors`  
- Optional `weights="distance"`

**Shared Behavior:**  
- Store training samples  
- Predict based on nearest neighbors  
- Evaluate via `evaluate_model()`  

**Limitations:**  
- Sensitive to feature scaling (dataset is unscaled)  
- Performance degrades in high‑dimensional spaces  
- KNN can be slow at prediction time

---

# Main Program Execution

The `if __name__ == "__main__":` block:

- Loads the Breast Cancer dataset  
- Splits data into training/testing sets  
- Runs all model variants  
- Appends results to a list  
- Converts results into a Pandas DataFrame  
- Saves results to `model_comparison_full.csv`  
- Prints the results table to the terminal  

This structure ensures the script can be imported without running the full pipeline.

---

# Project Limitations

- **No feature scaling** is applied, which affects SVC and KNN performance.  
- **Hyperparameter tuning is minimal**; models use only a few variations.  
- **Binary classification only** — evaluation function assumes two classes.  
- **No cross‑validation**, so results depend on a single train/test split.  
- **Dataset‑specific performance** — results may not generalize to other datasets.

---

# Output File

### `model_comparison_full.csv`
Contains:

- Model family  
- Variant name  
- Accuracy  
- Precision  
- Recall  
- F1 Score  

This file allows easy comparison and visualization outside the script.

---

# Summary

This project provides a clean, modular framework for comparing multiple machine learning models on the same dataset. Each function is designed for clarity and reusability, and the evaluation pipeline ensures consistent, interpretable results. The README documents the purpose, structure, and limitations of the project for future users or collaborators.
