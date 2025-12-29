import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from aif360.datasets import CompasDataset
from aif360.metrics import BinaryLabelDatasetMetric, ClassificationMetric

# 1. Load the COMPAS dataset
# AIF360 provides a built-in class for this dataset
# We define 'race' as the protected attribute
dataset_orig = CompasDataset(
    protected_attribute_names=['race'],
    privileged_classes=[['Caucasian']], 
    features_to_keep=['sex', 'age', 'age_cat', 'race', 'juv_fel_count', 
                      'priors_count', 'c_charge_degree']
)

# 2. Define Privileged and Unprivileged groups
# In this dataset, 1.0 = Caucasian, 0.0 = African-American
privileged_groups = [{'race': 1.0}]
unprivileged_groups = [{'race': 0.0}]

# 3. Calculate Dataset Metrics (Statistical Parity)
metric_orig = BinaryLabelDatasetMetric(dataset_orig, 
                                       unprivileged_groups=unprivileged_groups,
                                       privileged_groups=privileged_groups)

print(f"Statistical Parity Difference: {metric_orig.statistical_parity_difference():.4f}")
print(f"Disparate Impact Ratio: {metric_orig.disparate_impact():.4f}")

# 4. Analyze Error Rates (False Positive Rate Disparity)
# We treat the COMPAS score as the prediction and 'two_year_recid' as ground truth
dataset_pred = dataset_orig.copy()
dataset_pred.labels = dataset_orig.scores # Using actual COMPAS risk scores

metric_class = ClassificationMetric(dataset_orig, dataset_pred,
                                     unprivileged_groups=unprivileged_groups,
                                     privileged_groups=privileged_groups)

fpr_unprivileged = metric_class.false_positive_rate(privileged=False)
fpr_privileged = metric_class.false_positive_rate(privileged=True)

# 5. Visualization
groups = ['African-American', 'Caucasian']
fpr_values = [fpr_unprivileged, fpr_privileged]

plt.figure(figsize=(8, 5))
plt.bar(groups, fpr_values, color=['salmon', 'skyblue'])
plt.ylabel('False Positive Rate (FPR)')
plt.title('Disparity in False Positive Rates by Race')
plt.ylim(0, 0.6)
for i, v in enumerate(fpr_values):
    plt.text(i, v + 0.02, f"{v:.2%}", ha='center', fontweight='bold')
plt.show()