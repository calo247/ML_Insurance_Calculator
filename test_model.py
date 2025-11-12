import pandas as pd
import numpy as np
import time
from sklearn.metrics import accuracy_score, confusion_matrix
from model_evaluation import set_premium

print("\nLoading test data...")
test_data = pd.read_csv('./data/test_data.csv', index_col=None)
test_claims = pd.read_csv('./data/test_claims.csv', index_col=None)
print(f"Test set size: {len(test_data)} customers")
print(f"Actual claim rate: {test_claims['claim'].mean():}")

print("\n" + "="*60)
print("Running set_premium() function")
print("="*60)

start_time = time.time()
results = set_premium(test_data)
end_time = time.time()
runtime = end_time - start_time
print(f"\nFunction completed in {runtime:} seconds")

print("\n" + "="*60)
print("Prediction accuracy")
print("="*60)

y_true = test_claims['claim'].values
y_pred_proba = results['p_claim'].values
y_pred_binary = (y_pred_proba >= 0.5).astype(int)
accuracy = accuracy_score(y_true, y_pred_binary)
tn, fp, fn, tp = confusion_matrix(y_true, y_pred_binary).ravel()
sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
print(f"\nAccuracy: {accuracy:}")
print(f"Sensitivity: {sensitivity:}")
print(f"Specificity: {specificity:}")

print("\n" + "="*60)
print("Customer selection")
print("="*60)

selected = results['desired_customer'].values
n_selected = selected.sum()
total_coverage = test_data.loc[selected, 'coverage_amount'].sum()
print(f"\nCustomers selected: {n_selected} out of {len(test_data)} ({n_selected/len(test_data)*100:.1f}%)")
print(f"Total coverage: ${total_coverage:,}")

print("\n" + "="*60)
print("Profit calculation")
print("="*60)

selected_p_claims = results.loc[selected, 'p_claim'].values
selected_coverages = test_data.loc[selected, 'coverage_amount'].values
selected_premiums = results.loc[selected, 'premium'].values
expected_costs = selected_p_claims * selected_coverages
expected_profit = (selected_premiums - expected_costs).sum()
print(f"\nExpected profit: ${expected_profit:,}")

actual_claims = test_claims.loc[selected, 'claim'].values
actual_costs = actual_claims * selected_coverages
actual_profit = (selected_premiums - actual_costs).sum()
print(f"Actual profit: ${actual_profit:,}")
print(f"Difference: ${actual_profit - expected_profit:,}")


total_premiums_collected = selected_premiums.sum()
total_claims_paid = actual_costs.sum()
print(f"\nTotal premiums collected: ${total_premiums_collected:,}")
print(f"Total claims paid out: ${total_claims_paid:,}")
print(f"Profit margin: {(actual_profit / total_premiums_collected * 100):,}%")

n_claims_selected = actual_claims.sum()
print(f"\nClaims among selected customers: {n_claims_selected} out of {n_selected} ({n_claims_selected/n_selected*100:.1f}%)\n")
