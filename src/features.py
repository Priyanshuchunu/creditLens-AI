import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

STATUS = ["PAY_0", *[f"PAY_{i}" for i in range(2, 7)]]
BILLS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAYMENTS = [f"PAY_AMT{i}" for i in range(1, 7)]
FIELDS = ["LIMIT_BAL", *STATUS, *BILLS, *PAYMENTS]
NAMES = [*FIELDS, "latest_utilization", "average_utilization", "months_behind",
         "maximum_delay", "payment_to_bill", "recent_bill_change"]


def engineer(frame):
    x = frame[FIELDS].apply(pd.to_numeric, errors="coerce")
    limit = x.LIMIT_BAL.where(x.LIMIT_BAL > 0)
    status = x[STATUS].where(x[STATUS].isin(range(-2, 10)))
    x[STATUS] = status
    x["latest_utilization"] = x[BILLS[0]] / limit
    x["average_utilization"] = x[BILLS].mean(axis=1) / limit
    x["months_behind"] = (status > 0).sum(axis=1).where(status.notna().any(axis=1))
    x["maximum_delay"] = status.max(axis=1)
    x["payment_to_bill"] = x[PAYMENTS].sum(axis=1, min_count=1) / x[BILLS].clip(lower=0).sum(axis=1, min_count=1).clip(lower=1)
    x["recent_bill_change"] = (x[BILLS[0]] - x[BILLS[1]]) / limit
    return x.replace([np.inf, -np.inf], np.nan)


class FinancialFeatures(BaseEstimator, TransformerMixin):
    def fit(self, frame, y=None):
        x = engineer(frame)
        self.lower_ = x.quantile(.005)
        self.upper_ = x.quantile(.995)
        self.median_ = x.clip(self.lower_, self.upper_, axis=1).median().fillna(0)
        return self

    def transform(self, frame):
        return engineer(frame).clip(self.lower_, self.upper_, axis=1).fillna(self.median_)
