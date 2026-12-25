# Dataset card

I-Cheng Yeh, *Default of Credit Card Clients* (2009), UCI Machine Learning Repository, dataset 350, DOI 10.24432/C55S3H, CC BY 4.0. Training downloads the original XLS archive. The run records its SHA-256. [UCI dataset](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)

The dataset contains 30,000 credit card customers in Taiwan, with repayment and billing observations from April to September 2005. The target is next-month credit card default. A single historical dataset cannot establish performance for another market, time period, product, or loan default.

| Source fields | Meaning and use |
|---|---|
| LIMIT_BAL | Credit limit, NT dollars |
| PAY_0, PAY_2 through PAY_6 | Most recent through oldest repayment status. Positive values are months overdue. Source status values −2, −1 and 0 are retained as ordered codes because documentation for all values varies. |
| BILL_AMT1 through BILL_AMT6 | Statement amounts, NT dollars. Negative balances are allowed. |
| PAY_AMT1 through PAY_AMT6 | Payments, NT dollars |
| ID | Dataset identifier, excluded |
| SEX and AGE | Offline group audit only |
| EDUCATION and MARRIAGE | Excluded, including sparse or undocumented categories |
| default payment next month | Binary target |

The evaluation report records development missingness, quantiles and class balance. Preprocessing learns 0.5th and 99.5th percentile caps and median imputation within each fitting split. Raw and engineered variables share the same preprocessing code at serving time. Source data stays out of Git.
