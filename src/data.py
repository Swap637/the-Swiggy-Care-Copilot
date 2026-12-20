import os
import pandas as pd
import numpy as np

def read_orders(path: str = "data/raw/orders.csv"):
    #read orders csv and return it as a pandas dataframe
    return pd.read_csv(path)

def read_customers(path="data/raw/customers.csv"):
    #readcustome csv and return it as a pandas dataframe
    return pd.read_csv(path)

def audit_orders(df: pd.DataFrame):
    # return task 4 thing like 'shape', 'dtypes', 'missing', 'duplicates', 'describe'
    return {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str),
        "missing": df.isna().sum(),
        "duplicates": int(df.duplicated().sum()),
        "describe": df.describe(),
    }

# task 3 done with creation of this fucntion to read and return shape and missing , duplicate the dataframes for orders and customers
