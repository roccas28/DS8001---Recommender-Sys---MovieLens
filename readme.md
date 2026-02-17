# Analysis of Recommender System Algorithms - Movies Dataset
**Course:** DS 8001: Design of Algorithms and Programming for Massive Data  
**Student:** Roccas Raveendran
**Student ID:** 500853856  
**Date:** December 12, 2025

------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

## Project Overview
This project performs a detailed empirical analysis of five recommender system algorithms applied to "The Movies Dataset" (Kaggle). It compares the performance of User-based CF, Item-based CF, Pure SVD, BellKor SVD (Biased), and Content-Based Filtering via 5-Fold Cross-Validation on both predictive accuracy (RMSE, MAE) and ranking quality (Precision, MAP, F1).

------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

## Project Structure
The codebase is modularized into five Python scripts & 3 folders:

### 1. `preprocessing.py`
Handles data ingestion, cleaning, and cross-validation splitting.
* **`load_data()`**: Loads the raw Kaggle datasets (`ratings_small.csv`, `links.csv`, `movies_metadata.csv`, `keywords.csv`).
* **`clean_metadata(metadata, keywords, links)`**:
    * Parses stringified JSON columns (genres, keywords) into Python lists.
    * Resolves ID mismatches between MovieLens and TMDB IDs using `links.csv`.
    * Creates the **"Text Soup"** feature (Overview + Tagline + Keywords) for the Content-Based model.
* **`get_kfold_data(ratings, n_splits=5)`**:
    * A generator function that yields `(train_data, test_data)` tuples for 5-Fold Cross-Validation.
    * Ensures consistent random shuffling for reproducibility.

### 2. `recommenders.py`
Contains implementations of the algorithms.
* **Class `CollaborativeFiltering`**:
    * **Modes:** User-User (`mode='user'`) or Item-Item (`mode='item'`).
    * **`fit()`**: Constructs the Utility Matrix and computes the Cosine Similarity matrix (User x User or Item x Item).
    * **`predict()`**: Generates ratings using a weighted average of the Top-$k$ nearest neighbors ($k=20$).
* **Class `MatrixFactorizationSGD`**:
    * **Modes:** Pure SVD (`use_bias=False`) or BellKor SVD (`use_bias=True`).
    * **`fit()`**: Optimizes user ($P_u$) and item ($Q_i$) latent factor vectors using **Stochastic Gradient Descent (SGD)**.
    * **Parameters:** Learning Rate ($\gamma=0.005$), Regularization ($\lambda=0.02$), Factors ($f=20$).
* **Class `ContentBased`**:
    * **`fit()`**: Manually computes **TF-IDF** vectors from the movie metadata "soup" (without using `TfidfVectorizer`).
    * **`predict_rating()`**: Predicts user interest based on the Cosine Similarity between a target movie's TF-IDF vector and the vectors of movies in the user's history.

### 3. `evaluation.py`
Utility functions for calculating performance metrics.
* **`calculate_rmse_mae(model, test_data)`**: Computes Root Mean Squared Error (RMSE) and Mean Absolute Error (MAE) for rating accuracy.
* **`calculate_ranking_metrics(...)`**:
    * Evaluates the model's ability to rank items correctly.
    * Generates a Top-10 recommendation list for every user in the test set.
    * Computes **Precision@10**, **Recall@10**, **F1-Score**, and **Mean Average Precision (MAP)**.

### 4. `main.py`
Script that ties everything together.
* **Workflow**:
    1.  Loads and preprocesses data.
    2.  Initiates the **5-Fold Cross-Validation** loop.
    3.  For each fold, trains all 5 algorithms and records their training time.
    4.  Evaluates each model on the test fold for Accuracy and Ranking.
* **Outputs**:
    * `final_full_results.csv`: A summary table with averaged metrics across all folds.
    * `detailed_fold_results.csv`: Raw performance data for every algorithm on every fold (used for plotting).

### 5. `plots.py`
Generates visualization artifacts for the report using `detailed_fold_results.csv`.
* **`plot_boxplot_rmse.png`**: A Box Plot showing the variance and stability of RMSE across the 5 folds.
* **`plot_lineplot_map.png`**: A Line Plot tracking ranking performance (MAP) across folds to identify data sensitivity.
* **`plot_scatter_tradeoff.png`**: An "Efficiency Frontier" scatter plot visualizing the trade-off between Training Time (x-axis) and Accuracy (y-axis).

### 6. `Data/`
Folder containing the Kaggle dataset files.

### 7.`Ref_Papers/`
Folder containing the papers referenced.

### 8.`Output/`
Folder containing outputs of main.py & plots.py

------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

## Installation & Requirements
This project requires **Python - ideally latest version as of writing (3.14)**.

1. **Install Dependencies:**
   Ensure you have the necessary libraries installed by running:
   ```bash
   pip install -r requirements.txt

