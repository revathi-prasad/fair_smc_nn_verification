import gurobipy as gp
import z3
import numpy as np
import sys

sys.path.append("../")

from neural_network import NeuralNetwork
from solver import Solver

class FairnessSolver(Solver):
    
    def __init__(self, disturb, diff):
        
        super(FairnessSolver, self).__init__()
        self.disturb = disturb # disturbance at inputs (vector)
        self.diff = diff # output difference (value)
        
    def init(self):
        
        self.loss_contract = False
        if not self.classification_contract:
            self.done = True
            return
        
        # 1: initialize solver and boolean variables
        self.sat_solver = z3.Solver()
        
        self.network_bool_1 = [[]]
        self.network_bool_2 = [[]]

        for l in range(1, len(self.nn.num_neuron)-1): # internal layers
            self.network_bool_1.append([])
            self.network_bool_2.append([])
            for i in self.nn.nonlinear_neuron[l]: # The number of nonlinear neurons
                self.network_bool_1[-1].append(z3.Bool("{}_{}_{}".format("b1", l, i)))
                self.network_bool_2[-1].append(z3.Bool("{}_{}_{}".format("b2", l, i)))

        # 2: initialize linear program solver and (real, relu, slack) variables
        self.lp_solver = gp.Model()
        self.lp_solver.params.Method = 4 #?
        
        # the first layer                
        self.net_var_1 = [np.array(self.lp_solver.addVars(self.nn.num_neuron[0], lb = -1* GRB.INFINITY).values())]
        self.relu_var_1 = [[]]
        self.slack_var_1 = [[]]
        
        self.net_var_2 = [np.array(self.lp_solver.addVars(self.nn.num_neuron[0], lb = -1* GRB.INFINITY).values())]
        self.relu_var_2 = [[]]
        self.slack_var_2 = [[]]
        
        for l in range(1, len(self.nn.num_neuron) - 1):
            self.net_var_1.append(np.array(self.lp_solver.addVars(self.nn.num_neuron[l], lb = -1* GRB.INFINITY).values()))
            self.relu_var_1.append(np.array(self.lp_solver.addVars(self.nn.num_neuron[l]).values()))
            self.slack_var_1.append(np.array(self.lp_solver.addVars(self.nn.num_neuron[l]).values()))
            
            self.net_var_2.append(np.array(self.lp_solver.addVars(self.nn.num_neuron[l], lb = -1* GRB.INFINITY).values()))
            self.relu_var_2.append(np.array(self.lp_solver.addVars(self.nn.num_neuron[l]).values()))
            self.slack_var_2.append(np.array(self.lp_solver.addVars(self.nn.num_neuron[l]).values()))

        # the last layer
        self.net_var_1.append(np.array(self.lp_solver.addVars(self.nn.num_neuron[-1], lb = -1* GRB.INFINITY).values()))
        self.relu_var_1.append([])
        self.slack_var_1.append([])
        
        self.net_var_2.append(np.array(self.lp_solver.addVars(self.nn.num_neuron[-1], lb = -1* GRB.INFINITY).values()))
        self.relu_var_2.append([])
        self.slack_var_2.append([])
        
        self.lp_solver.update()
        
        # 3: set constraints
        # input layer
        for i in range(self.nn.num_neuron[0]):
            self.lp_solver.addConstr(self.net_var_1[0][i] >= self.nn.bound_before_activation[0][i,0])
            self.lp_solver.addConstr(self.net_var_1[0][i] <= self.nn.bound_before_activation[0][i,1])
            
            self.lp_solver.addConstr(self.net_var_2[0][i] >= self.nn.bound_before_activation[0][i,0])
            self.lp_solver.addConstr(self.net_var_2[0][i] <= self.nn.bound_before_activation[0][i,1])
            
            # disturb between 2 networks
            self.lp_solver.addConstr(self.net_var_1[0][i] - self.net_var_2[0][i] >= -1 * self.disturb[i])
            self.lp_solver.addConstr(self.net_var_1[0][i] - self.net_var_2[0][i] <= self.disturb[i])
        
        # internal layer
        self.nn.set_necessary_constraint(self.lp_solver, self.net_var_1, self.relu_var_1, self.slack_var_1)
        self.nn.set_neuron_constraint(None, self.lp_solver, self.net_var_1, self.relu_var_1, self.slack_var_1)
        
        self.nn.set_necessary_constraint(self.lp_solver, self.net_var_2, self.relu_var_2, self.slack_var_2)
        self.nn.set_neuron_constraint(None, self.lp_solver, self.net_var_2, self.relu_var_2, self.slack_var_2)
        
        # output layer
        self.nn.set_output_constraint(self.lp_solver, self.net_var_1)
        self.nn.set_output_constraint(self.lp_solver, self.net_var_2)

        # 4: contract bool and contract constraint
        output_layer = len(self.nn.num_neuron) - 1
        
        self.contract_bool = []
        self.contract_constraint = []
        for i in range(self.nn.num_neuron[-1]):
            self.contract_constraint.extend(self.net_var_1[-1][i] - self.net_var_2[-1][i] >= self.diff)
            self.contract_constraint.extend(self.net_var_1[-1][i] - self.net_var_2[-1][i] <= -1 * self.diff)
        
        self.contract_bool = [z3.Bool("contract_{}".format(i)) for i in range(len(self.contract_constraint))]
        self.sat_solver.add(z3.Or(self.contract_bool))
        
        self.lp_solver.update()
        
    def check_lp(self):
        # Use "DUAL"
        neuron_status_1 = self.check_neuron_status()
        neuron_status_2 = neuron_status_1.copy()
        
        contract_status = self.check_contract_status()
        print("neuron_status: {}, {}".format(neuron_status_1, neuron_status_2))
        print("contract_status: {}".format(contract_status))
        
        neuron_constraint = []
        contract_constraint = self.set_contract_constraint(contract_status) ## add constract lp constraint if 
        trivial_constraint = []
                
        while True:
            #print("neuron_status: {}, {}".format(neuron_status_1, neuron_status_2))
            #print("contract_status: {}".format(contract_status))
            self.set_lp_objective(neuron_status_1, neuron_status_2)
            solved = self.solve_lp()
            
            if (solved):
                ## Solve the original SSF and find counter-examples
                ## Counter-example produced from SSF will be better than reduced-SSF
                checked = self.check_solution(neuron_status_1, neuron_status_2, trivial_constraint)
                if checked:
                    self.remove_lp_constraint(neuron_constraint, contract_constraint, trivial_constraint)
                    return []
            else:
                conflict = self.compute_lp_dual(neuron_status_1, neuron_status_2, contract_status)
                
                self.remove_lp_constraint(neuron_constraint, contract_constraint, trivial_constraint)
                return conflict
        
            ###
            assert_neuron_status_from_model = self.assert_neuron_status(neuron_status_1, neuron_status_2)
            self.remove_lp_constraint(neuron_constraint, [], trivial_constraint)
                

    def set_lp_objective(self, neuron_status_1, neuron_status_2):
        objective = gp.LinExpr()

        # self.certificate == "DUAL":
        for l in range(1, len(self.nn.num_neuron) - 1):
            for i, s in enumerate(neuron_status_1[l]):
                if s == 1:
                    pos = self.nn.nonlinear_neuron_position(l, i)
                    objective += l * self.slack_var_1[l][pos]  ## sum of slack variables
                elif s == -1:
                    pos = self.nn.nonlinear_neuron_position(l, i)
                    objective += l * self.relu_var_1[l][pos]
            
            for i, s in enumerate(neuron_status_2[l]):
                if s == 1:
                    pos = self.nn.nonlinear_neuron_position(l, i)
                    objective += l * self.slack_var_2[l][pos]  ## sum of slack variables
                elif s == -1:
                    pos = self.nn.nonlinear_neuron_position(l, i)
                    objective += l * self.relu_var_2[l][pos]

        self.lp_solver.setObjective(objective)
        self.lp_solver.update()
    
    def check_solution(self, neuron_status_1, neuron_status_2, trivial_constraint):

        objective = gp.LinExpr()
        for l in range(1, len(self.nn.num_neuron) - 1):
            #
            for idx, status in enumerate(neuron_status_1[l]):
                pos = self.nn.nonlinear_neuron_position(l, idx)
                if status == 1:
                    trivial_constraint.append(self.lp_solver.addConstr(self.slack_var_1[l][pos] == 0))
                elif status == -1:
                    trivial_constraint.append(self.lp_solver.addConstr(self.relu_var_1[l][pos] == 0))
                elif status == 0:
                    objective += (self.slack_var_1[l][pos] + self.relu_var_1[l][pos])
                else: assert(False)
            #
            for idx, status in enumerate(neuron_status_2[l]):
                pos = self.nn.nonlinear_neuron_position(l, idx)
                if status == 1:
                    trivial_constraint.append(self.lp_solver.addConstr(self.slack_var_2[l][pos] == 0))
                elif status == -1:
                    trivial_constraint.append(self.lp_solver.addConstr(self.relu_var_2[l][pos] == 0))
                elif status == 0:
                    objective += (self.slack_var_2[l][pos] + self.relu_var_2[l][pos])
                else: assert(False)

        self.lp_solver.setObjective(objective)
        self.lp_solver.update()
        self.lp_solver.optimize()
        assert(self.lp_solver.Status == 2)
        
        # counter-example
        input_data_1 = np.array([b.x for b in self.net_var_1[0]])
        input_data_2 = np.array([b.x for b in self.net_var_2[0]])
        
        output_1 = self.nn.evaluate(input_data_1)
        output_2 = self.nn.evaluate(input_data_2)
        
        target_1 = np.argmax(output_1)
        target_2 = np.argmax(output_2)        
        
        print("input data: {}, {}".format(input_data_1, input_data_2))
        #print("output: {}, {}".format(output_1, output_2))
        print("target: {}, {}".format(target_1, target_2))
        #  print("loss: {}".format(loss))
        #  if self.debug:
        #      print("input data: {}".format(input_data))
        #      for v in self.net_var:
        #          data = np.array([b.x for b in v])
        #          print("data: {}".format(data))
        #      print("target: {}".format(self.nn.evaluate(input_data)))
        #      input()

        ## check if the output examples are real counter-examples.
        if target_1 != target_2:
            self.solution = ([input_data_1, input_data_2], [output_1, output_2])
            return True
        else:
            return False
        

    def compute_lp_dual(self, neuron_status_1, neuron_status_2, contract_status):
        #
        # Initialize the conflict_assignments
        conflict = []
        #  if the solver can find a feasible point, remove constraint with zero dual variables
        if self.lp_solver.Status == 2:
            # Find certificate
            for l in range(1, len(self.nn.num_neuron) - 1):
                for idx, status in enumerate(neuron_status_1[l]):
                    pos = self.nn.nonlinear_neuron_position(l, idx) # nonlinear_neuron never updates?
                    if status == 1 and self.slack_var_1[l][pos].RC < 1:
                        conflict.append(z3.Not(self.network_bool_1[l][idx]))
                    elif status == -1 and self.relu_var_1[l][pos].RC < 1:
                        conflict.append(self.network_bool_1[l][idx])
                    #  print("layer: {}, idx: {}, pos: {}".format(l, idx, pos))
                    #  print("dual slack var: {}".format(self.slack_var[l][pos].RC))
                    #  print("dual relu var: {}".format(self.relu_var[l][pos].RC))

                for idx, status in enumerate(neuron_status_2[l]):
                    pos = self.nn.nonlinear_neuron_position(l, idx)
                    if status == 1 and self.slack_var_2[l][pos].RC < 1:
                        conflict.append(z3.Not(self.network_bool_2[l][idx]))
                    elif status == -1 and self.relu_var_2[l][pos].RC < 1:
                        conflict.append(self.network_bool_2[l][idx])
                
            idx_array = np.where(contract_status == 1)[0]
            #  print(contract_status)
            #  print(self.output_idx)
            #  print(idx_array)
            #  input()
            for pos in idx_array:
                conflict.append(z3.Not(self.contract_bool[pos]))
        #if the solver can not find a feasible point, the conflict will be only output constraint.
        else:
            idx_array = np.where(contract_status == 1)[0]
            for pos in idx_array:
                conflict.append(z3.Not(self.contract_bool[pos]))
        if self.debug:
            print("conflict: {}".format(conflict))
            input()
        return conflict
    
    def assert_neuron_status(self, neuron_status_1, neuron_status_2):
        num_assertion = 0
        num = 1
        
        for l in range(1, len(self.nn.num_neuron) - 1):
            net_var = [self.net_var[l][self.nn.nonlinear_neuron_position(l, i)] for i, n in enumerate(neuron_status_1[l])]
            net_var += [self.net_var[l][self.nn.nonlinear_neuron_position(l, i)] for i, n in enumerate(neuron_status_2[l])]
            net_var = np.array(net_var)
            
            relu_var = [self.relu_var[l][self.nn.nonlinear_neuron_position(l, i)].x for i, n in enumerate(neuron_status_1[l])]
            relu_var += [self.relu_var[l][self.nn.nonlinear_neuron_position(l, i)].x for i, n in enumerate(neuron_status_2[l])]
            relu_var = np.array(relu_var)
            
            slack_var = [self.slack_var[l][self.nn.nonlinear_neuron_position(l, i)].x for i, n in enumerate(neuron_status_1[l])]
            slack_var = [self.slack_var[l][self.nn.nonlinear_neuron_position(l, i)].x for i, n in enumerate(neuron_status_1[l])]
            
            data = np.minimum(relu_var, slack_var)
            idx_array = np.argsort(data)[::-1]  ## larger value first, just like PeregriNN
            
            for idx, pos in enumerate(idx_array):
                if pos > len(neuron_status_1[l]):
                    pos = pos - len(neuron_status_1[l])
                    neuron_status = neuron_status_2
                else:
                    neuron_status = neuron_status_1
                
                if data[pos] > 0 and neuron_status[l][pos] == 0:
                    if net_var[pos].x >= 0:
                        neuron_status[l][pos] = 1
                        #  neuron_status[l][pos] = -1
                    else:
                        neuron_status[l][pos] = -1
                        #  neuron_status[l][pos] = 1
                    num_assertion += 1
                if num_assertion == num:
                    return False
    
        assert(num_assertion > 0)
        return False