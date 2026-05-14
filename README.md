# AML Case Study: House Price Prediction

This repository contains an end-to-end Applied Machine Learning (AML) case study using the Ames Housing dataset from OpenML. The notebook builds and compares multiple regression models for predicting house sale prices.

## Project Objective

Predict `SalePrice` using tabular housing features and compare the performance of:
- Linear Regression
- Ridge Regression (with hyperparameter tuning)
- Lasso Regression (with hyperparameter tuning)

## Repository Structure

- `aml_case_study.ipynb`: Main notebook with data loading, preprocessing, model training, tuning, and evaluation
- `requirements.txt`: Python dependencies for reproducibility
- `.gitignore`: Standard ignores for Python/Jupyter projects

## Dataset

- Source: OpenML
- Dataset name: `house_prices` (Ames Housing)
- Loaded in notebook via `fetch_openml(name="house_prices", as_frame=True)`

## Methodology Overview

1. Data loading and basic cleaning
2. Train/test split
3. Feature-type aware preprocessing
- Numeric: median imputation + scaling
- Categorical: most-frequent imputation + one-hot encoding
4. Pipeline-based model training
5. Hyperparameter tuning with `GridSearchCV` for Ridge/Lasso
6. Evaluation using RMSE, MAE, R^2, and explained variance
7. Coefficient analysis for interpretability
8. Diagnostic plots (actual vs predicted, residual analysis)

## How To Run

1. Create and activate a virtual environment (recommended)
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Start Jupyter:

```bash
jupyter notebook
```

4. Open `aml_case_study.ipynb` and run all cells in order

## Key Outputs

- Model performance comparison table
- Best alpha values for Ridge/Lasso from cross-validation
- Feature importance insights through coefficients
- Visual diagnostics for prediction quality and residual behavior

## Notes

- Results can vary slightly due to environment/library versions.
- The notebook uses a fixed train/test random seed (`random_state=42`) for consistency.

## Suggested Improvements

- Add tree-based baselines (Random Forest, XGBoost/LightGBM)
- Apply log-transform to target for potential error reduction
- Add feature selection and model persistence
- Export a concise experiment report (metrics + plots)

## Author

Prepared by Pratik Amane.
