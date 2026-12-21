# Part B: Modelling Report
## 1. Customer Segmentation

### K-Means Evaluation (K = 2 to 6)
Total unique customers: 1048                                                                                         

--- K-Means Results (K = 2 to 6) ---
| K | Inertia | Silhouette Score |
|---|---|---|
| 2 | 1473.63 | 0.5337 |
| 3 | 465.91 | 0.7000 |
| 4 | 362.45 | 0.5825 |
| 5 | 305.23 | 0.5777 |
| 6 | 260.35 | 0.4919 |

--- Segment Profile Table ---
|   segment |   num_customers |   mean_orders_90d |   mean_aov_inr |   mean_tenure_days |   order_refund_rate_pct |
|----------:|----------------:|------------------:|---------------:|-------------------:|------------------------:|
|         0 |             366 |              2.22 |         325.95 |              60.99 |                   11.41 |
|         1 |             412 |             14    |         278.58 |             704.57 |                    9.9  |
|         2 |             270 |              5.12 |         740    |             510.99 |                   12.78 |
(.venv) PS C:\Users\JOHN\Desktop\IIT_Docs\IITP_Capstone_Project\swiggy-care-copilot> ^C