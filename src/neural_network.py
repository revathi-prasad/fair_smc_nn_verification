import gurobipy as gp
import numpy as np
import pandas as pd

eps = 1E-3
 
class NeuralNetwork():
    __slots__ = ('weight', "biase", "num_neuron", "output", "target", "bound_before_activation", "equation_before_activation", "equation_after_activation", "neuron_status", "nonlinear_neuron")

    def __init__(self):
        """
        Constructor method
        """
        #  set by load_model
        self.weight                     = [] # weight for each layer
        self.biase                      = [] # biase for each layer
        self.num_neuron                 = [] # number of neurons in each layer

        #  set by set_target
        self.output                     = []
        self.target                     = -1

        #  set by set_bound
        self.bound_before_activation    = [] # input bounds before activation function for each layer
        self.equation_before_activation = [] # equation before activation function for each layer
        self.equation_after_activation  = [] # equation after activation function for each layer
        self.neuron_status              = []
        self.nonlinear_neuron           = []

    def load_model(self, model):
        # reset the class variables
        self.__init__()
        # load model according to tensorflow or pytorch format
        if (isinstance(model, str) and model[-2:] == 'h5'):
            self.__load_tf_model(model)
        elif (isinstance(model, str) and model[-2:] == 'pt'):
            self.__load_pt_model(model)
        else: assert(False)

    def __load_tf_model(self, model):
        import tensorflow as tf
        model = tf.keras.models.load_model(model)

        state_dict = model.get_weights()

        self.weight.append([])
        self.biase.append([])
        for matrix in state_dict:
            if len(matrix.shape) == 2:
                self.weight.append(matrix.T);
                self.num_neuron.append(matrix.shape[0]);
            elif len(matrix.shape) == 1:
                self.biase.append(matrix);
            else: assert(False)

        self.num_neuron.append(len(self.biase[-1]));

    def __load_pt_model(self, model):
        import torch
        import torch.nn as nn

        state_dict = torch.jit.load(model, map_location=torch.device('cpu')).state_dict()
        #  state_dict = torch.load(model, map_location=torch.device('cpu'))

        self.weight.append([])
        self.biase.append([])
        for key, item in state_dict.items():
            if len(item.shape) == 2:
                self.weight.append(item.numpy());
                self.num_neuron.append(item.shape[1]);
            elif len(item.shape) == 1:
                self.biase.append(item.numpy());
            else: assert(False)
        
        self.num_neuron.append(len(self.biase[-1]));

    def set_target(self, output):
        if (self.weight == [] or self.biase ==  [] or self.num_neuron == []):
            raise ValueError("loading the model is required before setting the bound")
        else:
            # since the weight will be changed after setting target, the target can only be set once.
            assert(self.output == [])
            assert(self.target == -1)
            self.output = output
            self.target = np.argmax(output)

    def set_bound(self, lb, ub):
        # we should set bound after loading the model
        if (self.weight == [] or self.biase ==  [] or self.num_neuron == []):
            raise ValueError("loading the model is required before setting the bound")
        else:
            # setting the bound before activation function for each layer
            num_input = self.num_neuron[0]
            print(num_input)
            print(lb.shape)
            assert(lb.shape == (num_input,))
            assert(ub.shape == (num_input,))
            # the bound for the input layer is the input bound
            self.bound_before_activation = [np.hstack((np.expand_dims(lb, axis = 1), np.expand_dims(ub, axis = 1)))]
            self.bound_before_activation.extend([[]] * (len(self.num_neuron) - 1))

            # setting the equation after activation function for each layer
            self.equation_before_activation = [[]] * len(self.num_neuron)
            self.equation_after_activation = [[]] * len(self.num_neuron)

            self.compute_bound()

            self.neuron_status = [[]] * len(self.num_neuron)
            self.nonlinear_neuron = [[]] * len(self.num_neuron)
            self.__init_nonliear_neuron()

    def compute_bound(self, neuron_status = None):

        def compute_bound(equation, interval):
            # compute the interval for equations
            # return: np.ndarray([num_equations, 2])
            positive_eq = np.matmul(np.maximum(equation, 0), interval)
            negative_eq = np.matmul(np.minimum(equation, 0), interval)[:,[1,0]]
            return positive_eq + negative_eq
        def forward_linear(weight, bias, lower_eq, upper_eq):
            # compute the equations after linear transformation
            # return: np.ndarray([num_equations, num_variables])
            lower_eq_new = np.matmul(np.maximum(weight, 0), lower_eq) + np.matmul(np.minimum(weight, 0), upper_eq)
            upper_eq_new = np.matmul(np.maximum(weight, 0), upper_eq) + np.matmul(np.minimum(weight, 0), lower_eq)
            lower_eq_new[:,-1] += bias
            upper_eq_new[:,-1] += bias
            return lower_eq_new, upper_eq_new
        def forward_relu(lower_eq_bound, upper_eq_bound, lower_eq, upper_eq, positive_neuron = None, negative_neuron = None):
            # compute the equations after relu activation function
            # return shape: [num_equations, num_variables]

            #  First, handle lower equation
            lower_eq_new = np.zeros(lower_eq.shape)

            #    1. if the lower bound of the lower equation >= 0
            mask = lower_eq_bound[:,0] >= 0
            if np.any(mask):
                lower_eq_new[mask] = lower_eq[mask]

            #    2. if the lower bound of the lower equation < 0 and the upper bound of the lower equation > 0
            mask = np.logical_and(lower_eq_bound[:, 0] < 0, lower_eq_bound[:, 1] > 0)
            #  mask = np.logical_and(upper_eq_bound[:,1] > -1 * lower_eq_bound[:, 0], mask)
            if np.any(mask):
                slope = (lower_eq_bound[mask][:, 1] / (lower_eq_bound[mask][:, 1] - lower_eq_bound[mask][:, 0]))[:, np.newaxis]
                lower_eq_new[mask] = lower_eq[mask] * slope

            #  Then, handle upper euation
            upper_eq_new = np.zeros(upper_eq.shape)

            #  1. if the lower bound of the lower equation >= 0
            mask = upper_eq_bound[:,0] >= 0
            if np.any(mask):
                upper_eq_new[mask] = upper_eq[mask]
            #  2. if the lower bound of the lower equation < 0 and the upper bound of the lower equation > 0

            mask = np.logical_and(upper_eq_bound[:, 0] < 0, upper_eq_bound[:, 1] > 0)
            if np.any(mask):
                slope = (upper_eq_bound[:, 1][mask] / (upper_eq_bound[:, 1][mask] - upper_eq_bound[:, 0][mask]))[:, np.newaxis]
                upper_eq_new[mask] = upper_eq[mask] * slope
                upper_eq_new[:, -1][mask] -= ((upper_eq_bound[:, 1][mask] * upper_eq_bound[:, 0][mask]) / (upper_eq_bound[:, 1][mask] - upper_eq_bound[:, 0][mask]))

            # Finally, handle the situation when the neuron status is designated.
            #  print("positive neuron: {}".format(positive_neuron))
            #  print("negative neuron: {}".format(negative_neuron))
            #  print(lower_eq)
            #  print(upper_eq)

            if positive_neuron is not None and positive_neuron.size > 0:
                lower_eq_new[positive_neuron] = lower_eq[positive_neuron]
                upper_eq_new[positive_neuron] = upper_eq[positive_neuron]
            if negative_neuron is not None and negative_neuron.size > 0:
                lower_eq_new[negative_neuron] = 0
                upper_eq_new[negative_neuron] = 0
            return lower_eq_new, upper_eq_new

        #  First collect the interval and equation for input layer
        interval = np.vstack((self.bound_before_activation[0], np.ones((1,2))))
        lower_eq = np.hstack((np.eye(self.num_neuron[0]), np.zeros((self.num_neuron[0], 1))))
        upper_eq = lower_eq.copy()
        #  print(interval)
        #  print(lower_eq)
        #  input()
        # 
        
        for l in range(1, len(self.num_neuron)):
            #  Compute the eqution after the linear transformation
            lower_eq, upper_eq = forward_linear(self.weight[l], self.biase[l], lower_eq, upper_eq)

            lower_eq_bound = compute_bound(lower_eq, interval)
            upper_eq_bound = compute_bound(upper_eq, interval)
            #  print("l: {}".format(l))
            #  print(lower_eq)
            #  print(upper_eq)
            #  print(lower_eq_bound)
            #  print(upper_eq_bound)
            self.bound_before_activation[l] = np.hstack((lower_eq_bound[:,np.newaxis, 0], upper_eq_bound[:,np.newaxis, 1]))
            self.equation_before_activation[l] = [lower_eq.copy(), upper_eq.copy()]

            #  Compute the eqution after the relu activation
            if l != len(self.num_neuron) - 1:
                #  if neuron_status exists, then self.neuron_status and self.nonlinear_neuron must be initialized.
                if neuron_status is not None:
                    positive_neuron_no_assertion = np.where(self.neuron_status[l] == 1)[0]
                    positive_neuron_assertion = self.nonlinear_neuron[l][neuron_status[l] == 1]
                    positive_neuron = np.concatenate((positive_neuron_assertion, positive_neuron_no_assertion), axis = 0)

                    negative_neuron_no_assertion = np.where(self.neuron_status[l] == -1)[0]
                    negative_neuron_assertion = self.nonlinear_neuron[l][neuron_status[l] == -1]
                    negative_neuron = np.concatenate((negative_neuron_assertion, negative_neuron_no_assertion), axis = 0)
                    #  print(positive_neuron)
                    #  print(negative_neuron)
                    #  input()
                    lower_eq, upper_eq = forward_relu(lower_eq_bound, upper_eq_bound, lower_eq, upper_eq, positive_neuron, negative_neuron)
                else:
                    lower_eq, upper_eq = forward_relu(lower_eq_bound, upper_eq_bound, lower_eq, upper_eq)
                self.equation_after_activation[l] = [lower_eq.copy(), upper_eq.copy()]
            #  print(compute_bound(lower_eq, interval))
            #  print(compute_bound(upper_eq, interval))
            #  print(lower_eq)
            #  print(upper_eq)
            #  input()

        #  print("Bound before activation: {}".format(self.bound_before_activation))
        #  print("Equation before activation: {}".format(self.equation_before_activation))
        #  print("Equation after activation: {}".format(self.equation_after_activation))
        #  input()

    def __init_nonliear_neuron(self, ): #
        for l in range(1, len(self.num_neuron) - 1):
            active_neuron_mask = self.bound_before_activation[l][:, 0] >= 0
            inactive_neuron_mask = self.bound_before_activation[l][:, 1] <= 0
            self.neuron_status[l] = np.zeros((self.num_neuron[l],))
            self.neuron_status[l][active_neuron_mask] = 1
            self.neuron_status[l][inactive_neuron_mask] = -1
            self.nonlinear_neuron[l] = np.where(self.neuron_status[l] == 0)[0]

    def compute_new_neuron_status(self):
        #  We want to find the neurons that are previously nonlinear and now activate or inactivate
        active_neuron = [[]] * len(self.num_neuron)
        inactive_neuron = [[]] * len(self.num_neuron)
        for l in range(1, len(self.num_neuron) - 1):
            #  1. find out neurons that are originally nonlinear and are now active
            active_neuron_mask = self.bound_before_activation[l][self.nonlinear_neuron[l], 0] >= 0
            active_neuron[l] = np.where(active_neuron_mask == True)[0]
            #  print(active_neuron_layer)

            #  2. find out neurons that are originally nonlinear and are now active
            inactive_neuron_mask = self.bound_before_activation[l][self.nonlinear_neuron[l], 1] <= 0
            inactive_neuron[l] = np.where(inactive_neuron_mask == True)[0]
            #  print(inactive_neuron_layer)
            #  input()
        #  Since we determine the neuron status by the bound_before_activation, therefore neurons that are already in neuron_status will not be computed
        return active_neuron, inactive_neuron

    def set_necessary_constraint(self, solver, net_var, relu_var, slack_var):
        relu_slack_constraint = [[]]
        # Set internal linear constraint
        for l in range(1, len(self.num_neuron) - 1):
            input_data = net_var[l-1] if l == 1 else relu_var[l-1]
            expr = self.weight[l] @ input_data + self.biase[l]
            assert(len(expr) == self.num_neuron[l])

            relu_slack_constraint.append([])
            for i in range(self.num_neuron[l]):
                solver.addConstr(expr[i] == net_var[l][i])
                relu_slack_constraint[-1].append(solver.addConstr(relu_var[l][i] - net_var[l][i] == slack_var[l][i]))

                if self.neuron_status[l][i] == 1:
                    solver.addConstr(slack_var[l][i] == 0)
                elif self.neuron_status[l][i] == -1:
                    solver.addConstr(relu_var[l][i] == 0)

        output_layer = len(self.num_neuron) - 1
        expr = self.weight[output_layer] @ relu_var[output_layer - 1] + self.biase[output_layer]
        for i in range(self.num_neuron[-1]):
            solver.addConstr(expr[i] == net_var[output_layer][i])
        solver.update()
        return relu_slack_constraint

    def set_neuron_constraint(self, neuron_status, solver, net_var, relu_var, slack_var, trivial = True):
        # Construct constraint for lp solver
        neuron_constraint = [[]]
        trivial_constraint = []
        #  print(neuron_status)
        # Set internal linear constraint
        for l in range(1, len(self.num_neuron) - 1):
            neuron_constraint.append([])
            for idx, pos in enumerate(self.nonlinear_neuron[l]):
                pos = self.nonlinear_neuron[l][idx]
                lb = self.bound_before_activation[l][pos,0]
                ub = self.bound_before_activation[l][pos,1]

                neuron_constraint[-1].append([])
                if (neuron_status is not None and neuron_status[l][idx] == 1) or lb >= 0:
                    assert(lb < 0) # lb must be less than 0 if we didn't recompute the bound.
                    neuron_constraint[-1][-1].append(solver.addConstr(slack_var[l][pos] == 0))

                    #  eq = self.equation_before_activation[l][1][pos, :-1]
                    #  constant = self.equation_before_activation[l][1][pos,-1]
                    #  neuron_constraint[-1][-1].append(solver.addConstr(np.sum(eq * net_var[0]) + constant >= 0))
                elif (neuron_status is not None and neuron_status[l][idx] == -1) or ub <= 0:
                    assert(ub > 0) # ub must be greater than 0 if we didn't recompute the bound.
                    neuron_constraint[-1][-1].append(solver.addConstr(relu_var[l][pos] == 0))

                    #  eq = self.equation_before_activation[l][0][pos, :-1]
                    #  constant = self.equation_before_activation[l][0][pos,-1]
                    #  neuron_constraint[-1][-1].append(solver.addConstr(np.sum(eq * net_var[0]) + constant <= 0))
                else:
                    neuron_constraint[-1][-1].append(None)
                    if (trivial):
                        # looser bound: example (0, 5) check notes
                        trivial_constraint.append(solver.addConstr(relu_var[l][pos] <= ub / (ub - lb) * (net_var[l][pos] - lb)))

                        eq = self.equation_after_activation[l][0][pos, :-1]
                        constant = self.equation_after_activation[l][0][pos,-1]
                        trivial_constraint.append(solver.addConstr(relu_var[l][pos] >= np.sum(eq * net_var[0]) + constant))

                        # constraints to check for bounds computed for each x' 
                        # tighter bound: (0, 1), (2, 5)
                        eq = self.equation_after_activation[l][1][pos, :-1]
                        constant = self.equation_after_activation[l][1][pos,-1]
                        trivial_constraint.append(solver.addConstr(relu_var[l][pos] <= np.sum(eq * net_var[0]) + constant))
        solver.update()
        return neuron_constraint, trivial_constraint

    def set_output_constraint(self, solver, net_var):
        # Set output linear constraint
        output_layer = len(self.num_neuron) - 1

        for i in range(self.num_neuron[-1]):
            solver.addConstr(net_var[output_layer][i] >= self.bound_before_activation[output_layer][i,0])
            solver.addConstr(net_var[output_layer][i] <= self.bound_before_activation[output_layer][i,1])

            eq = self.equation_before_activation[output_layer][0][i, :-1]
            constant = self.equation_before_activation[output_layer][0][i,-1]
            solver.addConstr(net_var[output_layer][i] >= np.sum(eq * net_var[0]) + constant)

            eq = self.equation_before_activation[output_layer][1][i, :-1]
            constant = self.equation_before_activation[output_layer][1][i,-1]
            solver.addConstr(net_var[output_layer][i] <= np.sum(eq * net_var[0]) + constant)

        solver.update()

    # def set_output_constract_constraint(self, solver, net_var):
    # # def set_output_constract_constraint(self, solver, net_var_1, net_var_2):
        
    #     # To Do: Need to edit this part of the code to set output constraints.
    #     output_layer = len(self.num_neuron) - 1
    #     idx = np.argsort(self.bound_before_activation[output_layer][:,1])[::-1] # argsort upper bounds from b to s
    #     # print("Initial idx: ", idx)
    #     mask = self.bound_before_activation[output_layer][idx, 1] > self.bound_before_activation[output_layer][self.target,0]
    #     # print("Initial mask: ", mask)
    #     mask[idx == self.target] = False
    #     # print("Final Mask: ", mask)
    #     idx = idx[mask]
    #     # print("After editing idx: ", idx)
    #     constraint = []
    #     for i in idx:
    #         constraint.append(net_var[output_layer][i] >= 0.5)
    #         constraint.append(net_var[output_layer][i] <= 0.5)
    #         print("Output Contract Constraint: ", constraint)
    #     return constraint

    # def set_loss_constract_constraint(self, solver, net_var, loss_bound):
    #     output_layer = len(self.num_neuron) - 1
    #     var = net_var[output_layer]
    #     var_len = len(var)

    #     constraint = []
    #     for combination in range(1 << var_len):
    #         expr = gp.LinExpr()
    #         for v in range(var_len):
    #             if combination & (1 << v):
    #                 expr += var[v] - self.output[v]
    #             else:
    #                 expr += -1 * (var[v] - self.output[v])
    #         constraint.append(expr >= loss_bound + eps)
    #         #  print(expr)
    #         #  input()

    #     #  print(constraint)
    #     #  input()
    #     return constraint

    def evaluate(self, data, sigmoid = False):
        prev = data
        for l in range(1, len(self.num_neuron)):
            W = self.weight[l]
            b = self.biase[l]

            if(l != len(self.num_neuron) - 1):
                net = np.matmul(W, prev) + b
                prev = np.maximum(0, net)
            else:
                prev = np.matmul(W, prev) + b
        
        # if softmax:
        #     prev = self.__softmax(prev)

        if sigmoid:
            prev = self.__sigmoid(prev)
        
        # print("prev: ", prev)

        return prev

    @staticmethod
    # def __softmax(x):
    #     e_x = np.exp(x)
    #     return e_x / np.sum(e_x)
    
    @staticmethod
    def __sigmoid(x):
        return 1 / (1 + np.exp(-x))

    def nonlinear_neuron_position(self, layer, idx):
        # print("Non-Linear Neuron Position: ", self.nonlinear_neuron[layer][idx], layer, idx)
        return self.nonlinear_neuron[layer][idx]

    def check_status(self, layer, idx):
        return self.neuron_status[layer][idx]

    def check_current_status(self, layer, idx):
        if self.neuron_status[layer][idx] == 0:
            if self.bound_before_activation[layer][idx, 0] >= 0:
                return 1
            elif self.bound_before_activation[layer][idx, 1] <= 0:
                return -1
            else:
                return 0
        else:
            return self.neuron_status[layer][idx]

    def __str__(self):
        def __str_format(data, num_space = 0):
            return ('\n' + ' ' * num_space).join(str(data).split('\n'))
        res = 'Neural Network:\n'
        res += "  Weight:\n"
        for w in self.weight[1:]:
            res += "    shape: {}\n".format(w.shape)
            res += "    data: {}\n".format(__str_format(w, 10))
        res += "  Biase:\n"
        for b in self.biase[1:]:
            res += "    shape: {}\n".format(b.shape)
            res += "    data: {}\n".format(__str_format(b, 10))
        res += "  Neurons: {}\n".format(self.num_neuron)

        res += "  Bound before Activation Function:\n"
        for l, b in enumerate(self.bound_before_activation):
            res += "    layer: {}\n".format(l)
            res += "      data: {}\n".format(__str_format(b, 12))
            if l > 0 and l < len(self.num_neuron) - 1:
                res += "      coefficient: {}\n".format(__str_format(b[:,1]/ (b[:,1] - b[:,0]), 19))
                res += "      rhs: {}\n".format(__str_format(-(b[:, 0] * b[:,1])/ (b[:,1] - b[:,0]), 11))
        res += "  Equation before Activation Function:\n"
        for l, eq in enumerate(self.equation_before_activation):
            if eq != []:
                lb, ub = eq
                res += "    layer: {}\n".format(l)
                res += "      lower equation: {}\n".format(__str_format(lb, 22))
                res += "      upper equation: {}\n".format(__str_format(ub, 22))
        res += "  Equation after Activation Function:\n"
        for l, eq in enumerate(self.equation_after_activation):
            if eq != []:
                lb, ub = eq
                res += "    layer: {}\n".format(l)
                res += "      lower equation: {}\n".format(__str_format(lb, 22))
                res += "      upper equation: {}\n".format(__str_format(ub, 22))
        res += "  Neuron Status and Nonlinear Neuron:\n"
        if self.neuron_status and self.nonlinear_neuron:
            for l in range(1, len(self.num_neuron) - 1):
                res += "    layer: {}\n".format(l)
                res += "      neuron status: {}\n".format(__str_format(self.neuron_status[l], 22))
                res += "      nonlinear neuron: {}\n".format(__str_format(self.nonlinear_neuron[l], 24))
        res += "  Target: {}\n".format(self.target)
        res += "  Output: {}\n".format(self.output)
        

        return res





if __name__ == "__main__":
    # from PIL import Image
    # image = Image.open("data/MNIST/image/train_2.jpg")
    # #  image = Image.open("data/test/image/image_shine.png")
    # #  image = Image.open("data/test/image/image_1.jpg")
    # image = np.array(image).reshape((-1))/255.0
    # #  delta = 0.6
    # delta = 0.01
    #  delta = 1

    # image = np.zeros((1,))
    # delta = 0.1
    # lb = image - delta
    # ub = image + delta

    nn = NeuralNetwork()
    #  nn.load_model("/Users/revathiprasad/Documents/GitHub/smc_nn_verification/data/Adult/model/net_32.pt")
    #  nn.load_model("data/MNIST/model/net_64.pt")
    #  nn.load_model("data/MNIST/model/net_32.pt")
    #  nn.load_model("data/test/model/test_shine.pt")
    #  nn.load_model("data/test/model/test_1.pt")

    #  target = nn.evaluate(image)
    #  nn.set_target(target)
    #  print(image)
    #  print(target)
    
    # test_df_raw = pd.read_csv("/Users/revathiprasad/Documents/GitHub/smc_nn_verification/data/Adult/adult_test.csv")
    # test_cols = ['categories__Race_Amer-Indian-Eskimo', 'categories__Race_Asian-Pac-Islander', 'categories__Race_Black', 'categories__Race_Other', 'categories__Race_White', 
                # 'categories__Sex_Female', 'categories__Sex_Male', 'normalise__Age', 'normalise__fnlwgt', 'normalise__Education-Num', 'normalise__Capital Gain', 
                # 'normalise__Capital Loss', 'normalise__Hours per week', 'categories__Workclass_Federal-gov', 
                # 'categories__Workclass_Local-gov', 'categories__Workclass_Never-worked', 'categories__Workclass_Private', 
                # 'categories__Workclass_Self-emp-inc', 'categories__Workclass_Self-emp-not-inc', 'categories__Workclass_State-gov', 
                # 'categories__Workclass_Without-pay', 'categories__Workclass_nan', 'categories__Education_10th', 'categories__Education_11th', 
                # 'categories__Education_12th', 'categories__Education_1st-4th', 'categories__Education_5th-6th', 'categories__Education_7th-8th', 
                # 'categories__Education_9th', 'categories__Education_Assoc-acdm', 'categories__Education_Assoc-voc', 'categories__Education_Bachelors', 
                # 'categories__Education_Doctorate', 'categories__Education_HS-grad', 'categories__Education_Masters', 'categories__Education_Preschool', 
                # 'categories__Education_Prof-school', 'categories__Education_Some-college', 'categories__Martial Status_Divorced', 'categories__Martial Status_Married-AF-spouse', 
                # 'categories__Martial Status_Married-civ-spouse', 'categories__Martial Status_Married-spouse-absent', 'categories__Martial Status_Never-married', 
                # 'categories__Martial Status_Separated', 'categories__Martial Status_Widowed', 'categories__Occupation_Adm-clerical', 
                # 'categories__Occupation_Armed-Forces', 'categories__Occupation_Craft-repair', 'categories__Occupation_Exec-managerial', 
                # 'categories__Occupation_Farming-fishing', 'categories__Occupation_Handlers-cleaners', 'categories__Occupation_Machine-op-inspct', 
                # 'categories__Occupation_Other-service', 'categories__Occupation_Priv-house-serv', 'categories__Occupation_Prof-specialty', 
                # 'categories__Occupation_Protective-serv', 'categories__Occupation_Sales', 'categories__Occupation_Tech-support', 
                # 'categories__Occupation_Transport-moving', 'categories__Occupation_nan', 'categories__Relationship_Husband', 
                # 'categories__Relationship_Not-in-family', 'categories__Relationship_Other-relative', 'categories__Relationship_Own-child', 
                # 'categories__Relationship_Unmarried', 'categories__Relationship_Wife', 'categories__Country_Cambodia', 'categories__Country_Canada', 
                # 'categories__Country_China', 'categories__Country_Columbia', 'categories__Country_Cuba', 'categories__Country_Dominican-Republic', 
                # 'categories__Country_Ecuador', 'categories__Country_El-Salvador', 'categories__Country_England', 'categories__Country_France', 
                # 'categories__Country_Germany', 'categories__Country_Greece', 'categories__Country_Guatemala', 'categories__Country_Haiti', 
                # 'categories__Country_Holand-Netherlands', 'categories__Country_Honduras', 'categories__Country_Hong', 'categories__Country_Hungary', 
                # 'categories__Country_India', 'categories__Country_Iran', 'categories__Country_Ireland', 'categories__Country_Italy', 
                # 'categories__Country_Jamaica', 'categories__Country_Japan', 'categories__Country_Laos', 'categories__Country_Mexico', 
                # 'categories__Country_Nicaragua', 'categories__Country_Outlying-US(Guam-USVI-etc)', 'categories__Country_Peru', 
                # 'categories__Country_Philippines', 'categories__Country_Poland', 'categories__Country_Portugal', 'categories__Country_Puerto-Rico', 
                # 'categories__Country_Scotland', 'categories__Country_South', 'categories__Country_Taiwan', 'categories__Country_Thailand', 
                # 'categories__Country_Trinadad&Tobago', 'categories__Country_United-States', 'categories__Country_Vietnam', 'categories__Country_Yugoslavia', 
                # 'categories__Country_nan']
    
    # y_test = test_df_raw.iloc[:,109].values
    # print(y_test)
    # test_df = test_df_raw.drop(columns=['Unnamed: 0','Labels'], axis=1)
    # test_df = test_df.loc[:,test_cols]
    # x_test = test_df.iloc[:,:].values
    # lb_non_sensitive_data = x_test[:,7:].min(axis=0).reshape(101,1)
    # ub_non_sensitive_data = x_test[:,7:].max(axis=0).reshape(101,1)
    # lb_sensitive_data = np.zeros((7,1))
    # ub_sensitive_data = np.ones((7,1))

    # print(lb_sensitive_data.shape)
    # print(lb_non_sensitive_data.shape)
    # lb = np.vstack((lb_sensitive_data, lb_non_sensitive_data))
    # ub = np.vstack((ub_sensitive_data, ub_non_sensitive_data))

    # lb = lb.flatten()
    # ub = ub.flatten()

    #  nn.set_bound(lb, ub)
    #  print(nn.neuron_status)
    #  print(len(np.nonzero(nn.neuron_status[1] == 1)[0]) + len(np.nonzero(nn.neuron_status[2] == 1)[0]))
    #  print(len(np.nonzero(nn.neuron_status[1] == -1)[0]) + len(np.nonzero(nn.neuron_status[2] == -1)[0]))
    #  print(len(np.nonzero(nn.neuron_status[1] == 0)[0]) + len(np.nonzero(nn.neuron_status[2] == 0)[0]))
    #  print(nn.bound_before_activation[2])
    #  print(nn.equation_after_activation[1])
    #  input()

    #  print(nn)
    #  print(nn.equation_before_activation[3][0][:, -1])
    #  print(nn.equation_before_activation[3][1][:, -1])
    #  print(nn.equation_after_activation[1][0][:, -1])
    #  print(nn.equation_after_activation[1][1][:, -1])
    #  print(nn.evaluate(image))
    #  print(nn.evaluate(image, True))
    #  input()
    # neuron_status = [[]]
    # for i in range(1, len(nn.num_neuron) - 1):
    #     neuron_status.append(np.zeros((len(nn.nonlinear_neuron[i]),)))
    # neuron_status.append([])
    # print(neuron_status)

    # neuron_status[1][0] = -1
    # neuron_status[1][1] = -1
    # neuron_status[2][0] = 1
    # print(neuron_status)


    #  nn.compute_bound(nn.neuron_status)

    #  print(nn)
    #  print(neuron_status)
    #  print(nn.compute_new_neuron_status())
    #  print(nn.nonlinear_neuron)
    #  print(nn.equation_before_activation[2][0][13])
    #  print(nn.equation_after_activation[2][0][13])
    #  l = np.load("lower.npy")
    #  print(np.max(np.abs(nn.equation_before_activation[2][0] - l)))
    #  x = np.argmax(np.abs(nn.equation_before_activation[2][0] - l))
    #  print(np.unravel_index(x, l.shape))
    #  print(l[13] - nn.equation_before_activation[2][0][13])
    #  print(nn.equation_after_activation[2][0][13])
    #  print(l)
    #  print(nn.equation_after_activation[2][0])
    #  nn.__init_nonliear_neuron()
    #  print(nn.nonlinear_neuron)
    #  print(nn)
    #  print(nn.bound_before_activation[2])
    #  print(nn.equation_after_activation[1])