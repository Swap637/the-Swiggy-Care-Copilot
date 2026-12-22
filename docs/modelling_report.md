# Modelling Report

## 1. Customer Segmentation (K-Means)

### K Selection Metrics

|   K |   Inertia |   Silhouette Score |
|----:|----------:|-------------------:|
|   2 |   1473.63 |             0.5337 |
|   3 |    465.91 |             0.7    |
|   4 |    362.45 |             0.5825 |
|   5 |    305.23 |             0.5777 |
|   6 |    260.35 |             0.4919 |

### Justification for Chosen K

TODO: Write 2–4 sentences justifying K=3 using both inertia (elbow) and silhouette score.

### Segment Profile Table

|   segment |   num_customers |   mean_orders_90d |   mean_aov_inr |   mean_tenure_days |   order_refund_rate_pct |
|----------:|----------------:|------------------:|---------------:|-------------------:|------------------------:|
|         0 |             366 |              2.22 |         325.95 |              60.99 |                   11.41 |
|         1 |             412 |             14    |         278.58 |             704.57 |                    9.9  |
|         2 |             270 |              5.12 |         740    |             510.99 |                   12.78 |
