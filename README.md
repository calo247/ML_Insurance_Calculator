## Overview
Machine learning system that predicts insurance claim probabilities, sets competitive premiums, and selects profitable customers within a $100M budget constraint.

## Operating Instructions

### 1. Data Preparation
```bash
python prepare_data.py
```
- Splits data into 80% training, 20% test
- Stratified by claim status to maintain class balance
- Creates: `train_data.csv`, `train_claims.csv`, `test_data.csv`, `test_claims.csv`
- **Run this once before training**

### 2. Model Training
```bash
python model_dev.py
```
- Uses Optuna with TPE for Bayesian hyperparameter optimization
- Trains XGBoost classifier with 5-fold cross-validation
- Optimizes for ROC-AUC metric
- Saves trained model to `trained_model.pkl`
- **Adjust n_trials in code for more/fewer optimization trials (default: 20)**

### 3. Model Evaluation
```bash
python test_model.py
```
- Loads trained model and test data
- Evaluates accuracy, sensitivity, specificity
- Reports customer selection and profit metrics
- **Run after training to validate performance**

### 4. Production Use
The `model_evaluation.py` file contains the `set_premium()` function called by the grading system:
- Input: DataFrame of customer data
- Output: DataFrame with p_claim, desired_customer, premium columns

## Files
- `prepare_data.py` - Data splitting script
- `model_dev.py` - Training and hyperparameter optimization
- `model_evaluation.py` - Production inference code
- `test_model.py` - Performance evaluation script
- `trained_model.pkl` - Saved XGBoost model
- `written_responses.md` - Assignment question answers
- `algorithm_diagram.md` - System architecture diagram
- `presentation_notes.md` - Technical explanation notes

## Requirements
- Python 3.x
- pandas
- numpy
- scikit-learn
- xgboost
- optuna

## Key Features
- XGBoost gradient boosting with class imbalance handling
- Bayesian hyperparameter optimization (Optuna TPE)
- Risk-weighted greedy customer selection algorithm
- Competitive premium pricing using expected utility theory

