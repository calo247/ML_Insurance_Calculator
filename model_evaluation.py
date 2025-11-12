import pandas as pd
import numpy as np
import pickle
import os

def utility(amount):
    utility = -263.31 + 22.09 * np.log(amount + 150000)
    return utility

def calculate_premium(p_claim, coverage_amount):

    u_no_insurance = p_claim * utility(-coverage_amount) + (1 - p_claim) * utility(0)
    max_premium = 150000 - np.exp((u_no_insurance + 263.31) / 22.09)
    expected_cost = p_claim * coverage_amount
    competitive_premium = np.nextafter(expected_cost, np.inf)

    if max_premium < competitive_premium:
        return 0.0

    return competitive_premium

def greedy_customer_selection(p_claims, coverages, budget):

    n_customers = len(p_claims)
    expected_losses = p_claims * coverages
    sorted_indices = np.argsort(expected_losses)
    selected = np.zeros(n_customers, dtype=bool)
    total_coverage = 0

    for idx in sorted_indices:
        if total_coverage + coverages[idx] <= budget:
            selected[idx] = True
            total_coverage += coverages[idx]

    return selected, total_coverage

def set_premium(customer_data: pd.DataFrame) -> pd.DataFrame:
    """
    Accepts a dataframe of data on potential customers, identifies which customers to take on, and sets premiums for them.
    This function may load a saved model (previously trained using supervised learning) to save time.
    :param customer_data: a dataframe with the same columns as customer_data.csv
    :return: a DataFrame of the same lenght as customer_data, with the following columns:
            p_claim:  your estimated probability that each customer in customer_data will make a claim
            desired_customer:  a boolean column indicating which customers you want to take on
            premium:    the amount of the premium to charge each customer
    """

    model_path = 'trained_model.pkl'
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found. Please run model_dev.py first.")

    with open(model_path, 'rb') as f:
        model = pickle.load(f)

    coverage_amounts = customer_data['coverage_amount'].values
    X_features = customer_data.drop('coverage_amount', axis=1)
    p_claims = model.predict_proba(X_features)[:, 1]
    premiums = np.array([calculate_premium(p_claim, coverage) for p_claim, coverage in zip(p_claims, coverage_amounts)])
    profitable_mask = premiums > 0

    if profitable_mask.sum() > 0:
        profitable_indices = np.where(profitable_mask)[0]
        profitable_p_claims = p_claims[profitable_mask]
        profitable_coverages = coverage_amounts[profitable_mask]

        selected_profitable, total_coverage = greedy_customer_selection(
            profitable_p_claims, profitable_coverages, 100_000_000
        )

        selected = np.zeros(len(customer_data), dtype=bool)
        selected[profitable_indices[selected_profitable]] = True
        print(f"\nSelected {selected.sum()} customers")
        print(f"Total coverage: ${total_coverage:,}")
    else:
        print("\nNo profitable customers found in set!")
        selected = np.zeros(len(customer_data), dtype=bool)

    result = pd.DataFrame({
        'p_claim': p_claims,
        'desired_customer': selected,
        'premium': premiums
    })

    return result
