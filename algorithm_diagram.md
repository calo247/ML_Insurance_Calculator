AI generated flow diagram

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         DATA PREPARATION (prepare_data.py)              │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                    ┌───────────────┴───────────────┐
                    │  customer_data.csv (100K)     │
                    │  customer_claims.csv (100K)   │
                    └───────────────┬───────────────┘
                                    │
                            train_test_split
                         (stratified, random_state=48)
                                    │
                    ┌───────────────┴───────────────┐
                    │                               │
            ┌───────▼──────┐               ┌───────▼──────┐
            │  TRAIN (80%) │               │  TEST (20%)  │
            │   80K rows   │               │   20K rows   │
            └───────┬──────┘               └──────────────┘
                    │
                    │
┌───────────────────▼─────────────────────────────────────────────────────┐
│                    MODEL TRAINING (model_dev.py)                        │
└─────────────────────────────────────────────────────────────────────────┘
                    │
        ┌───────────┴───────────┐
        │  Load training data   │
        │  Calculate imbalance  │
        │  scale_pos_weight     │
        └───────────┬───────────┘
                    │
        ┌───────────▼────────────────────────────────────────────┐
        │  BAYESIAN HYPERPARAMETER OPTIMIZATION (Optuna)         │
        │  ┌──────────────────────────────────────────────────┐  │
        │  │  For each of 100 trials:                         │  │
        │  │  1. Tree-structured Parzen Estimator (TPE)       │  │
        │  │     suggests hyperparameters                     │  │
        │  │  2. Create XGBoost model                         │  │
        │  │  3. Run 5-fold cross-validation (ROC-AUC)        │  │
        │  │  4. Report score back to Optuna                  │  │
        │  │  5. TPE learns and suggests next parameters      │  │
        │  └──────────────────────────────────────────────────┘  │
        │                        │                               │
        │             Best params (max ROC-AUC)                  │
        └────────────────────────┬───────────────────────────────┘
                                 │
                    ┌────────────▼────────────┐
                    │  Train Final Model      │
                    │  (XGBoost with best     │
                    │   params on full 80K)   │
                    └────────────┬────────────┘
                                 │
                    ┌────────────▼────────────┐
                    │  Evaluate on train set  │
                    │  - Accuracy             │
                    │  - Sensitivity          │
                    │  - Specificity          │
                    └────────────┬────────────┘
                                 │
                    ┌────────────▼────────────┐
                    │  Save trained_model.pkl │
                    └─────────────────────────┘


┌─────────────────────────────────────────────────────────────────────────┐
│              PRODUCTION INFERENCE (model_evaluation.py)                 │
│                      set_premium(customer_data)                         │
└─────────────────────────────────────────────────────────────────────────┘
                                 │
                    ┌────────────▼────────────┐
                    │  Load trained model     │
                    │  Load new customers     │
                    └────────────┬────────────┘
                                 │
        ┌────────────────────────▼─────────────────────────┐
        │  FOR EACH CUSTOMER:                              │
        │  ┌────────────────────────────────────────────┐  │
        │  │  1. Extract features (drop coverage_amt)   │  │
        │  │  2. Predict: p_claim = model.predict_proba │  │
        │  └────────────────┬───────────────────────────┘  │
        └───────────────────┼──────────────────────────────┘
                            │
        ┌───────────────────▼───────────────────────────────┐
        │  PREMIUM CALCULATION (calculate_premium):         │
        │  ┌─────────────────────────────────────────────┐  │
        │  │  1. u_no_ins = p × U(-cov) + (1-p) × U(0)   │  │
        │  │  2. max_prem = solve for P in:              │  │
        │  │     U(-P) = u_no_ins                        │  │
        │  │  3. expected_cost = p_claim × coverage      │  │
        │  │  4. competitive_prem = nextafter(exp_cost)  │  │
        │  │  5. IF max_prem < competitive_prem:         │  │
        │  │        RETURN 0.0 (unprofitable)            │  │
        │  │     ELSE:                                   │  │
        │  │        RETURN competitive_prem              │  │
        │  └─────────────────────────────────────────────┘  │
        └───────────────────┬───────────────────────────────┘
                            │
        ┌───────────────────▼───────────────────────────────┐
        │  Filter: profitable_mask = (premium > 0)          │
        └───────────────────┬───────────────────────────────┘
                            │
        ┌───────────────────▼────────────────────────────────┐
        │  CUSTOMER SELECTION (greedy_customer_selection)    │
        │  ┌──────────────────────────────────────────────┐  │
        │  │  1. Calculate expected_loss = p_claim × cov  │  │
        │  │  2. Sort by expected_loss (ascending)        │  │
        │  │     → Prioritizes low-risk customers         │  │
        │  │  3. Greedy loop through sorted customers:    │  │
        │  │     FOR each customer (lowest risk first):   │  │
        │  │       IF total_coverage + cov <= $100M:      │  │
        │  │          SELECT customer                     │  │
        │  │          total_coverage += coverage          │  │
        │  │       ELSE:                                  │  │
        │  │          SKIP customer                       │  │
        │  └──────────────────────────────────────────────┘  │
        └───────────────────┬────────────────────────────────┘
                            │
        ┌───────────────────▼────────────────────────────────┐
        │  RETURN DataFrame:                                 │
        │  - p_claim: predicted probabilities                │
        │  - desired_customer: boolean selection mask        │
        │  - premium: competitive premiums (or 0.0)          │
        └────────────────────────────────────────────────────┘
```
