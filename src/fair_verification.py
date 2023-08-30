import argparse
import matplotlib.pyplot as plt
import numpy as np
import signal
import sys
import pandas as pd

sys.path.append("../")

from neural_network import NeuralNetwork
from fairness_solver import FairnessSolver

def handler(signum, frame):
    raise Exception("TIMEOUT")
signal.signal(signal.SIGALRM, handler)
signal.alarm(6000)
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PeregriNN model checker") 
    # parser.add_argument('--network',default="/Users/revathiprasad/Documents/GitHub/smc_nn_verification/data/Adult/model/net_32_20.pt",help="path to neural network file")
    # parser.add_argument('--network',default="/Users/revathiprasad/Documents/GitHub/smc_nn_verification/data/Adult/model/net_32_16_20.pt",help="path to neural network file")
    # parser.add_argument('--network',default="/Users/revathiprasad/Documents/GitHub/smc_nn_verification/data/COMPAS/model/net_32_20.pt",help="path to neural network file")
    parser.add_argument('--network',default="/Users/revathiprasad/Documents/GitHub/smc_nn_verification/data/COMPAS/model/net_32_16_20.pt",help="path to neural network file")
    parser.add_argument('--data',default="/Users/revathiprasad/Documents/GitHub/smc_nn_verification/data/COMPAS/compas-scores-two-years-test.csv",help="path to test file")
    parser.add_argument('--eps', default= 0.5,type = float, help="eps perturbation")
    parser.add_argument('--diff',default = 0.001, type = float, help="output difference")
    parser.add_argument('--certificate', '-c', default = "DUAL", choices=['Dual', 'IIS'], help="certification")
    args = parser.parse_args()

    test_df_raw = pd.read_csv(args.data)
    test_cols = ['categories__race_African-American', 'categories__race_Asian', 'categories__race_Caucasian', 'categories__race_Hispanic', 'categories__race_Native American', 'categories__race_Other', 'categories__sex_Female', 'categories__sex_Male', 'categories__c_charge_degree_F', 'categories__c_charge_degree_M', 'categories__r_charge_degree_(CO3)', 'categories__r_charge_degree_(F1)', 'categories__r_charge_degree_(F2)', 'categories__r_charge_degree_(F3)', 'categories__r_charge_degree_(F5)', 'categories__r_charge_degree_(F6)', 'categories__r_charge_degree_(F7)', 'categories__r_charge_degree_(M1)', 'categories__r_charge_degree_(M2)', 'categories__r_charge_degree_(MO3)', 'categories__r_charge_degree_nan', 'categories__vr_charge_degree_(F1)', 'categories__vr_charge_degree_(F2)', 'categories__vr_charge_degree_(F3)', 'categories__vr_charge_degree_(F5)', 'categories__vr_charge_degree_(F6)', 'categories__vr_charge_degree_(F7)', 'categories__vr_charge_degree_(M1)', 'categories__vr_charge_degree_(M2)', 'categories__vr_charge_degree_(MO3)', 'categories__vr_charge_degree_nan', 'categories__type_of_assessment_Risk of Recidivism', 'categories__v_type_of_assessment_Risk of Violence', 'id', 'compas_screening_date', 'dob', 'age', 'juv_fel_count', 'decile_score', 'juv_misd_count', 'juv_other_count', 'priors_count', 'days_b_screening_arrest', 'c_jail_in', 'c_jail_out', 'c_offense_date', 'c_arrest_date', 'c_days_from_compas', 'is_recid', 'r_days_from_arrest', 'r_offense_date', 'r_jail_in', 'r_jail_out', 'violent_recid', 'is_violent_recid', 'vr_offense_date', 'decile_score.1', 'screening_date', 'v_decile_score', 'v_screening_date', 'in_custody', 'out_custody', 'priors_count.1', 'start', 'end', 'event']
    # test_cols = ['categories__Race_Amer-Indian-Eskimo', 'categories__Race_Asian-Pac-Islander', 'categories__Race_Black', 'categories__Race_Other', 'categories__Race_White', 
    #             'categories__Sex_Female', 'categories__Sex_Male', 'normalise__Age', 'normalise__fnlwgt', 'normalise__Education-Num', 'normalise__Capital Gain', 
    #             'normalise__Capital Loss', 'normalise__Hours per week', 'categories__Workclass_Federal-gov', 
    #             'categories__Workclass_Local-gov', 'categories__Workclass_Private', 
    #             'categories__Workclass_Self-emp-inc', 'categories__Workclass_Self-emp-not-inc', 'categories__Workclass_State-gov', 
    #             'categories__Workclass_Without-pay', 'categories__Education_10th', 'categories__Education_11th', 
    #             'categories__Education_12th', 'categories__Education_1st-4th', 'categories__Education_5th-6th', 'categories__Education_7th-8th', 
    #             'categories__Education_9th', 'categories__Education_Assoc-acdm', 'categories__Education_Assoc-voc', 'categories__Education_Bachelors', 
    #             'categories__Education_Doctorate', 'categories__Education_HS-grad', 'categories__Education_Masters', 'categories__Education_Preschool', 
    #             'categories__Education_Prof-school', 'categories__Education_Some-college', 'categories__Martial Status_Divorced', 'categories__Martial Status_Married-AF-spouse', 
    #             'categories__Martial Status_Married-civ-spouse', 'categories__Martial Status_Married-spouse-absent', 'categories__Martial Status_Never-married', 
    #             'categories__Martial Status_Separated', 'categories__Martial Status_Widowed', 'categories__Occupation_Adm-clerical', 
    #             'categories__Occupation_Armed-Forces', 'categories__Occupation_Craft-repair', 'categories__Occupation_Exec-managerial', 
    #             'categories__Occupation_Farming-fishing', 'categories__Occupation_Handlers-cleaners', 'categories__Occupation_Machine-op-inspct', 
    #             'categories__Occupation_Other-service', 'categories__Occupation_Priv-house-serv', 'categories__Occupation_Prof-specialty', 
    #             'categories__Occupation_Protective-serv', 'categories__Occupation_Sales', 'categories__Occupation_Tech-support', 
    #             'categories__Occupation_Transport-moving', 'categories__Relationship_Husband', 
    #             'categories__Relationship_Not-in-family', 'categories__Relationship_Other-relative', 'categories__Relationship_Own-child', 
    #             'categories__Relationship_Unmarried', 'categories__Relationship_Wife', 'categories__Country_Cambodia', 'categories__Country_Canada', 
    #             'categories__Country_China', 'categories__Country_Columbia', 'categories__Country_Cuba', 'categories__Country_Dominican-Republic', 
    #             'categories__Country_Ecuador', 'categories__Country_El-Salvador', 'categories__Country_England', 'categories__Country_France', 
    #             'categories__Country_Germany', 'categories__Country_Greece', 'categories__Country_Guatemala', 'categories__Country_Haiti', 
    #             'categories__Country_Holand-Netherlands', 'categories__Country_Honduras', 'categories__Country_Hong', 'categories__Country_Hungary', 
    #             'categories__Country_India', 'categories__Country_Iran', 'categories__Country_Ireland', 'categories__Country_Italy', 
    #             'categories__Country_Jamaica', 'categories__Country_Japan', 'categories__Country_Laos', 'categories__Country_Mexico', 
    #             'categories__Country_Nicaragua', 'categories__Country_Outlying-US(Guam-USVI-etc)', 'categories__Country_Peru', 
    #             'categories__Country_Philippines', 'categories__Country_Poland', 'categories__Country_Portugal', 'categories__Country_Puerto-Rico', 
    #             'categories__Country_Scotland', 'categories__Country_South', 'categories__Country_Taiwan', 'categories__Country_Thailand', 
    #             'categories__Country_Trinadad&Tobago', 'categories__Country_United-States', 'categories__Country_Vietnam', 'categories__Country_Yugoslavia']


    y_test = test_df_raw.iloc[:,-1].values
    # print(test_cols)
    test_df = test_df_raw.drop(columns='Unnamed: 0')
    test_df = test_df.drop(columns='two_year_recid')
    test_df = test_df.loc[:,test_cols]
    x_test = test_df.iloc[:,:].values
    # print(test_df.shape)
   

    # may have invalid datapoints
    # [0 0 0 0 0 0 0]
    # [1 1 1 1 1 1 1]

    # test_data = x_test.to_numpy()

    # The first 7 cols are sensitive attributes they are also categorical which means the input layer at these features 
    # can either be 0 or 1. There are different permutations and combinations of how input layer maybe represented especially with 
    # the first 7 features. This means that we don't necessarily need lb and ub. 
    # We need two arrays of input length with first 7 features with different inputs. Because we are only adding disturbance 
    # to sensitive attributes (in this case, not exactly disturbance)

    # delta = args.eps


    lb_non_sensitive_data = x_test[:,7:].min(axis=0).reshape(59,1)
    ub_non_sensitive_data = x_test[:,7:].max(axis=0).reshape(59,1)
    lb_sensitive_data = np.zeros((7,1)) # [0 0 0 0 0 0 0]
    ub_sensitive_data = np.ones((7,1)) # [1 1 1 1 1 1 1]

    # # print(lb_sensitive_data.shape)
    # # print(lb_non_sensitive_data.shape)
    lb = np.vstack((lb_sensitive_data, lb_non_sensitive_data)) # [0 0 0 0 0 0 0 min(col8) min(col9) .... min(col108)]
    ub = np.vstack((ub_sensitive_data, ub_non_sensitive_data)) # [1 1 1 1 1 1 1 max(col8) max(col9) .... max(col108)]

    lb = lb.flatten()
    ub = ub.flatten()

    dis_sensitive = np.ones((7,1)) 
    dis_non_sensitive = np.zeros((59,1))

    dis = np.vstack((dis_sensitive, dis_non_sensitive)) 
    # This is the disturb vector:
    # [1 1 1 1 1 1 1 0 0 0 .... 0]

    dis = dis.flatten()
    # print(dis)

    nn1 = NeuralNetwork()
    nn1.load_model(args.network)
    nn1.set_bound(lb, ub)

    nn2 = NeuralNetwork()
    nn2.load_model(args.network)
    nn2.set_bound(lb, ub)

    solver = FairnessSolver(nn1, nn2, dis, 0) 

    unsafe = solver.solve()

    if unsafe:
        counterExp, output = solver.solution
        solver.print_solution()