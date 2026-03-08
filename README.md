# Toxicity Classification with Machine Learning

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange.svg)
![XGBoost](https://img.shields.io/badge/XGBoost-Enabled-green.svg)
![Status](https://img.shields.io/badge/Project-Notebook--First-brightgreen.svg)
![License](https://img.shields.io/badge/License-MIT-lightgrey.svg)

## Overview

This project predicts whether a compound is toxic or non-toxic using molecular descriptor data. It is a binary classification task in cheminformatics, with the main workflow presented in a Google Colab notebook.

The repository is intentionally simple. The notebook is the main deliverable, and a standalone Python script is included for users who want a script-based version of the workflow.

## Project Objective

The goal is to predict the target column `Class`, which indicates whether a compound is toxic or non-toxic. 
This is a supervised binary classification problem. Since missing a toxic compound can be costly, the project evaluates models using not only accuracy but also recall, F1-score, and ROC-AUC.

## Dataset

The dataset contains 171 compounds and 1204 molecular descriptor features. 
The target column is `Class`, which indicates whether a compound is toxic or non-toxic.

This makes the dataset high-dimensional because the number of features is large relative to the number of samples.

- Non-toxic class: 115 samples
- Toxic class: 56 samples

The features include molecular descriptors such as topological, autocorrelation, electronic, and information-based variables.

## Workflow

The machine learning pipeline follows this sequence:

1. Load and inspect the dataset
2. Perform exploratory data analysis
3. Preprocess the data and handle missing values
4. Apply feature selection
5. Train and compare several machine learning models
6. Use nested cross-validation for more reliable evaluation
7. Interpret the best model using classification metrics and plots

## Models Evaluated

- Random Forest
- Gradient Boosting
- XGBoost
- AdaBoost
- Extra Trees

## Exploratory Data Analysis (EDA)

EDA was performed to better understand the dataset before modeling. This included:

- inspecting the dataset shape
- checking missing values
- analyzing class distribution
- visualizing correlations between features


## Feature Selection

Because the dataset contains a large number of features, feature selection was applied to reduce dimensionality and remove less informative variables.

Feature selection helps:

- reduce overfitting
- improve model interpretability
- reduce computational cost


## Validation Strategy

Because the dataset is relatively small and moderately imbalanced, nested cross-validation was used for model evaluation.

No traditional train-test split was used. Instead, the model was evaluated entirely using cross-validation, with:

- an inner loop for hyperparameter tuning
- an outer loop for unbiased performance evaluation

## Key Metrics

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

## Repository Structure

```bash
.
├── README.md
├── requirements.txt
├── .gitignore
├── LICENSE
├── data.csv
├── toxicity_classification.ipynb
└── toxicity_ml_pipeline.py
```

## How to Use

### Notebook

Open `toxicity_classification.ipynb` in Jupyter Notebook or Google Colab and run the cells in order.

### Script

Run the standalone script with:

```bash
python toxicity_ml_pipeline.py
```

The script expects `data.csv` to be in the project root.



## Results

The notebook contains the full model comparison, nested cross-validation scores, confusion matrix, ROC curve, and feature importance analysis.

## Future Improvements

- test additional feature selection methods
- calibrate predicted probabilities
- use SHAP for richer model interpretation
- explore imbalance-handling methods
- expand the dataset with more labeled compounds

## Conclusion

This project presents a complete machine learning workflow for toxicity prediction using molecular descriptor data. It emphasizes careful validation, practical model comparison, and reproducible analysis in a notebook-first format.

## License

This project is licensed under the MIT License. See `LICENSE` for details.
