# Exploratory Data Analysis (EDA) Findings

## (a) Five-Number Summary & Skewness

| Column               |   Minimum |   Q1 (25%) |   Median (50%) |   Q3 (75%) |   Maximum |   Skewness |
|:---------------------|----------:|-----------:|---------------:|-----------:|----------:|-----------:|
| order_value_inr      |      95   |      245   |          311   |      429   |      8874 |     12.594 |
| delivery_distance_km |       0.4 |        2.4 |            3.7 |        5.4 |        14 |      1.065 |
| actual_delivery_min  |      13   |       39   |           49   |       59   |       290 |      2.599 |
| restaurant_rating    |       2.5 |        3.7 |            4.1 |        4.4 |         5 |     -0.137 |

**Most skewed column:** `order_value_inr` (skewness = 12.594) is the most skewed because its upper tail extends sharply due to large corporate/group orders and injected extreme order values.

## (b) Outlier Counts (1.5 × IQR Rule)

| Column               |   Lower limit |   Upper limit |   Outlier Count |
|:---------------------|--------------:|--------------:|----------------:|
| order_value_inr      |        -31    |        705    |             410 |
| delivery_distance_km |         -2.1  |          9.9  |             105 |
| actual_delivery_min  |          9    |         89    |             105 |
| restaurant_rating    |          2.65 |          5.45 |              12 |

## (c) Correlation with `refund_requested` (Sorted by Absolute Value)

| Feature              |   Correlation |   Abs Correlation |
|:---------------------|--------------:|------------------:|
| actual_delivery_min  |        0.3323 |            0.3323 |
| restaurant_rating    |       -0.1226 |            0.1226 |
| order_hour           |        0.0784 |            0.0784 |
| items_count          |        0.0503 |            0.0503 |
| avg_order_value_inr  |        0.0366 |            0.0366 |
| orders_last_90d      |       -0.0364 |            0.0364 |
| customer_tenure_days |       -0.0175 |            0.0175 |
| delivery_distance_km |        0.0161 |            0.0161 |
| promised_eta_min     |        0.0143 |            0.0143 |
| customer_age         |       -0.0074 |            0.0074 |
| order_value_inr      |        0.0032 |            0.0032 |

## (d) Refund Rate (%) by Group

### By `city_tier`
| city_tier   |   Orders |   Refunds |   Refund_Rate_Pct |
|:------------|---------:|----------:|------------------:|
| Metro       |     3183 |       320 |             10.05 |
| Tier-2      |      817 |       107 |             13.1  |

### By `payment_mode`
| payment_mode     |   Orders |   Refunds |   Refund_Rate_Pct |
|:-----------------|---------:|----------:|------------------:|
| Card             |      743 |        80 |             10.77 |
| Cash on Delivery |      694 |        84 |             12.1  |
| UPI              |     2157 |       217 |             10.06 |
| Wallet           |      406 |        46 |             11.33 |

### By `weather`
| weather   |   Orders |   Refunds |   Refund_Rate_Pct |
|:----------|---------:|----------:|------------------:|
| Clear     |     3230 |       314 |              9.72 |
| Rain      |      770 |       113 |             14.68 |
