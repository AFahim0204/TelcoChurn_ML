import os , sys 
import pandas as pd 


sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.data.preprocess import preprocess_data
from src.features.build_features import build_feature

raw = 'data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv'
out = 'data/raw/telco_final.csv'

df = pd.read_csv(raw)

df = preprocess_data(df , target_col='Churn')

if 'Churn' in df.columns and df['Churn'].dtype == 'object':
    df['Churn'] = df['Churn'].str.strip().map({'No':0 , 'Yes':1}).astype('int64')

    assert df["Churn"].isna().sum() == 0, "Churn has NaNs after preprocess"
assert set(df["Churn"].unique()) <= {0, 1}, "Churn not 0/1 after preprocess"

df_processed = build_feature(df , target_col='Churn')

