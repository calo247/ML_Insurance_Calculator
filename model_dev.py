import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import cross_val_score
from xgboost import XGBClassifier
import optuna
import pickle

print("="*60)
print("Load and prepare data")
print("="*60)

train_data = pd.read_csv('./data/train_data.csv', index_col=None)
train_claims = pd.read_csv('./data/train_claims.csv', index_col=None)
y_train = train_claims['claim']
X_train = train_data.drop('coverage_amount', axis=1)

print(f"\nTrain set: {len(X_train)} samples")
print(f"  Claim rate: {y_train.mean():}")

print("\n" + "="*60)
print("Supervised learning")
print("="*60)

scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
print(f"\nClass imbalance ratio: {scale_pos_weight:}")

print("\nSetting up hyperparameter optimization with Optuna...")

def objective(trial):

    params = {
        'n_estimators': trial.suggest_int('n_estimators', 750, 1250),
        'max_depth': trial.suggest_int('max_depth', 10, 15),
        'learning_rate': trial.suggest_float('learning_rate', 0.0001, 0.5, log=True),
        'min_child_weight': trial.suggest_int('min_child_weight', 50, 100),
        'subsample': trial.suggest_float('subsample', 0.5, 0.8),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 0.8),
        'scale_pos_weight': scale_pos_weight,
        'random_state': 48,
        'eval_metric': 'logloss'
    }
    model = XGBClassifier(**params)
    scores = cross_val_score(model, X_train, y_train, cv=5, scoring='roc_auc', n_jobs=-1)

    return scores.mean()

study = optuna.create_study(direction='maximize', study_name='xgboost_optimization')
study.optimize(objective, n_trials=25, show_progress_bar=True)
best_params = study.best_params
best_score = study.best_value

print(f"\nBest parameters found:")
for param, value in best_params.items():
    print(f"  {param}: {value}")
print(f"\nBest cross-validation ROC-AUC score: {best_score:}")
print("="*60)

print("\nTraining final model with best parameters...")

final_params = best_params.copy()
final_params['scale_pos_weight'] = scale_pos_weight
final_params['random_state'] = 48
final_params['eval_metric'] = 'logloss'
final_params['verbosity'] = 2

model = XGBClassifier(**final_params)
model.fit(X_train, y_train)
print(f"\nModel training complete!")

print("\n" + "="*60)
print("Training set evaluation")
print("="*60)

y_train_pred = model.predict(X_train)
accuracy = accuracy_score(y_train, y_train_pred)
tn, fp, fn, tp = confusion_matrix(y_train, y_train_pred).ravel()
sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
specificity = tn / (tn + fp) if (tn + fp) > 0 else 0

print(f"\nTraining Set Metrics:")
print(f"  Accuracy: {accuracy:}")
print(f"  Sensitivity: {sensitivity:}")
print(f"  Specificity: {specificity:}")

print("\n" + "="*60)
print("Save model")
print("="*60)

print("\nSaving model to 'trained_model.pkl'...")
with open('trained_model.pkl', 'wb') as f:
    pickle.dump(model, f)
print("Model saved successfully!")
