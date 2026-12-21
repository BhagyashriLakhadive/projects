# Retail profitability classification

## Objective

Retail revenue does not necessarily imply profitability. Discounts, product costs, shipping expenses and product mix may turn apparently successful transactions into loss-making orders. The project used transaction-level analytics and classification to identify loss risk and inform pricing and operational review.

## Analytical workflow

- Standardize transaction and customer/segment attributes; inspect missing values, inconsistent categories and basic business distributions.
- Define a binary target from realized transaction contribution and analyze historical patterns by category, discount and customer segment.
- Construct features available at the decision point, excluding realized profit and other target-derived variables to prevent leakage.
- Compare logistic regression and random forest. Evaluate classification accuracy, precision, recall, F1 and ranking metrics. Separate model evaluation from the business decision threshold.

The original retail project reported **79% classification accuracy**. The public example has a separate synthetic dataset and independently computed metrics.

## Public implementation

[Executed notebook](walkthrough.ipynb) · [Python pipeline](demo.py) · [Computed results](example_results.json)

The notebook uses 8,000 fictional transactions with imbalanced loss labels, price, discount, estimated shipping and category information. A chronological train/validation/test split and preprocessing pipelines preserve temporal separation. Validation chooses the operating threshold using an illustrative false-negative/false-positive cost; a final unseen test compares accuracy, precision-recall, ROC AUC and confusion matrices.

Risk predictions support human review of discount and logistics decisions, not automatic cancellation of orders. Actual costs and thresholds require business-specific calibration. No original customer or transaction data is included.

## Results on the synthetic dataset

The validation-cost-selected Random forest had test accuracy 78.8%, precision 50.9%, recall 95.2% and ROC AUC 0.928. Loss prevalence was 22.2% overall; the threshold favors detecting losses while accepting false-positive review costs.
