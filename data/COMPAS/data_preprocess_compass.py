import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split


data_path = "/Users/revathiprasad/Documents/GitHub/smc_nn_verification/data/COMPAS/compas-scores-two-years.csv"
data = pd.read_csv(data_path)
features = data.columns.to_list()

date_feats = [feat for feat in data.columns if ('date' in feat) or ('in' in feat) or ('out' in feat)]
date_feats.append("dob")

for feat in date_feats:
    data[feat] = pd.to_datetime(data[feat])

# extracting year from date_feats columns
for feat in date_feats:
    data[feat] = pd.DatetimeIndex(data[feat]).year

desc_feats = [feat for feat in data.columns if 'desc' in feat]

data_ohe = data[["race","sex",'c_charge_degree','r_charge_degree','vr_charge_degree','type_of_assessment','v_type_of_assessment']]
ohe = ColumnTransformer([('categories',OneHotEncoder(dtype='int'),['race','sex','c_charge_degree','r_charge_degree','vr_charge_degree','type_of_assessment','v_type_of_assessment'])])
transformed_data = ohe.fit_transform(data_ohe)
cols = ohe.get_feature_names_out()

data_ohe = pd.DataFrame(transformed_data.todense(), columns=cols)
data = pd.concat([data_ohe, data], axis=1)
data = data.drop(['name', 'first', 'last','race','sex','score_text','v_score_text','age_cat','c_case_number','r_case_number','vr_case_number','c_charge_degree','r_charge_degree','vr_charge_degree','type_of_assessment','v_type_of_assessment'], axis=1)
data = data.drop(desc_feats, axis=1)

type_data = data.dtypes
object_features = type_data[type_data == "object"].index.to_list()

data = data.fillna(0)

dftrain, dftest = train_test_split(data, test_size=0.2)
dftrain.to_csv("/Users/revathiprasad/Documents/GitHub/smc_nn_verification/data/COMPAS/compas-scores-two-years-train.csv")
dftest.to_csv("/Users/revathiprasad/Documents/GitHub/smc_nn_verification/data/COMPAS/compas-scores-two-years-test.csv")

print(dftrain.info())
# print(dftest.info())