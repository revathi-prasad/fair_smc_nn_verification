import numpy as np
import pandas as pd
# from sklearn.compose import make_column_transformer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import OneHotEncoder


# To Do:
# Identify S, NS attributes

# age: continuous.
# fnlwgt: continuous. (number of people with same )
# education-num: continuous.
# capital-gain: continuous. 
# capital-loss: continuous. 
# hours-per-week: continuous.

# workclass: Private, Self-emp-not-inc, Self-emp-inc, Federal-gov, Local-gov, State-gov, Without-pay, Never-worked. 
# education: Bachelors, Some-college, 11th, HS-grad, Prof-school, Assoc-acdm, Assoc-voc, 9th, 7th-8th, 12th, Masters, 1st-4th, 10th, Doctorate, 5th-6th, Preschool. 
# marital-status: Married-civ-spouse, Divorced, Never-married, Separated, Widowed, Married-spouse-absent, Married-AF-spouse. 
# occupation: Tech-support, Craft-repair, Other-service, Sales, Exec-managerial, Prof-specialty, Handlers-cleaners, Machine-op-inspct, Adm-clerical, Farming-fishing, Transport-moving, Priv-house-serv, Protective-serv, Armed-Forces. 
# relationship: Wife, Own-child, Husband, Not-in-family, Other-relative, Unmarried. 
# race: White, Asian-Pac-Islander, Amer-Indian-Eskimo, Other, Black. 
# sex: Female, Male.  
# native-country: United-States, Cambodia, England, Puerto-Rico, Canada, Germany, Outlying-US(Guam-USVI-etc), India, Japan, 
# Greece, South, China, Cuba, Iran, Honduras, Philippines, Italy, Poland, Jamaica, Vietnam, Mexico, Portugal, Ireland, 
# France, Dominican-Republic, Laos, Ecuador, Taiwan, Haiti, Columbia, Hungary, Guatemala, Nicaragua, Scotland, Thailand, 
# Yugoslavia, El-Salvador, Trinadad&Tobago, Peru, Hong, Holand-Netherlands.

features = ["Age", "Workclass", "fnlwgt", "Education", "Education-Num", "Martial Status","Occupation", "Relationship", "Race", "Sex", "Capital Gain", "Capital Loss","Hours per week", "Country", "Target"] 
train_data = "/Users/revathiprasad/Documents/GitHub/smc_nn_verification/data/Adult/adult.data"
test_data = "/Users/revathiprasad/Documents/GitHub/smc_nn_verification/data/Adult/adult.test"

train = pd.read_csv(train_data, names=features, sep=r'\s*,\s*', engine='python', na_values="?")
test = pd.read_csv(train_data, names=features, sep=r'\s*,\s*', engine='python', na_values="?")

len_traindata = len(train)
adultdata = pd.concat([train, test])
adultdata = adultdata.dropna()

adultdata = adultdata.replace('<=50K', 0)
adultdata = adultdata.replace('>50K', 1)
labels = adultdata['Target']
del adultdata['Target']

feature_cols = ["Age", "fnlwgt", "Education-Num", "Capital Gain", "Capital Loss", "Hours per week", "Workclass", "Education", "Martial Status","Occupation", "Relationship", "Race", "Sex", "Country"] 

# normalise and ohe
scaler_ohe = ColumnTransformer([('normalise',StandardScaler(), ['Age','fnlwgt','Education-Num','Capital Gain','Capital Loss','Hours per week']),
                               ('categories',OneHotEncoder(dtype='int'),['Workclass','Education','Martial Status','Occupation','Relationship','Race','Sex','Country'])])

transformed_data = scaler_ohe.fit_transform(adultdata)
cols = scaler_ohe.get_feature_names_out()
data = pd.DataFrame(transformed_data.todense(), columns=cols)
data['Labels'] = labels.to_numpy()
dtrain_ = data[:len_traindata]
dtest_ = data[len_traindata:]

dtrain_.to_csv("/Users/revathiprasad/Documents/GitHub/smc_nn_verification/data/Adult/adult_train.csv")
dtest_.to_csv("/Users/revathiprasad/Documents/GitHub/smc_nn_verification/data/Adult/adult_test.csv")

print(dtrain_.info())
print(dtest_.info())