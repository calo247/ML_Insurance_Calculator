import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

customer_data = pd.read_csv('./data/customer_data.csv', index_col=None)
customer_claims = pd.read_csv('./data/customer_claims.csv', index_col=None)

train_data, test_data, train_claims, test_claims = train_test_split(
    customer_data, customer_claims,
    test_size=0.20,
    random_state=48,
    stratify=customer_claims['claim']
)

print(f"\nTrain set: {len(train_data)} samples ({len(train_data)/len(customer_data)*100:.0f}%)")
print(f"  Claim rate: {train_claims['claim'].mean():.4f}")
print(f"\nTest set: {len(test_data)} samples ({len(test_data)/len(customer_data)*100:.0f}%)")
print(f"  Claim rate: {test_claims['claim'].mean():.4f}\n")

train_data.to_csv('./data/train_data.csv', index=False)
train_claims.to_csv('./data/train_claims.csv', index=False)
test_data.to_csv('./data/test_data.csv', index=False)
test_claims.to_csv('./data/test_claims.csv', index=False)
