# Exploratory Data Analysis

Data source: **European Credit Card Fraud dataset (matches published row and fraud counts)**

| Measure | Value |
| --- | --- |
| Rows | 284,807 |
| Columns | 31 |
| Missing values | 0 |
| Duplicate rows | 1,081 |
| Legitimate | 284,315 |
| Fraud | 492 |
| Fraud share | 0.173% |
| Imbalance ratio | 577.9 : 1 |

## Amount by class

| Class | Count | Mean | Median | Maximum |
| --- | --- | --- | --- | --- |
| Legitimate | 284,315 | 88.29 | 22.00 | 25691.16 |
| Fraud | 492 | 122.21 | 9.25 | 2125.87 |

## Strongest linear correlation with Class

| Feature | Correlation |
| --- | --- |
| V17 | -0.326 |
| V14 | -0.303 |
| V12 | -0.261 |
| V10 | -0.217 |
| V16 | -0.197 |
| V3 | -0.193 |
| V7 | -0.187 |
| V11 | 0.155 |
| V4 | 0.133 |
| V18 | -0.111 |

## Figures

![amount_distribution](eda/amount_distribution.png)
![class_distribution](eda/class_distribution.png)
![correlation_matrix](eda/correlation_matrix.png)
![feature_distributions](eda/feature_distributions.png)
![missing_values](eda/missing_values.png)
![outliers](eda/outliers.png)
![time_analysis](eda/time_analysis.png)
