import gurobipy as gp
from gurobipy import GRB
import z3
import numpy as np
import sys

sys.path.append("../")

from neural_network import NeuralNetwork
from solver import Solver

eps = 1e-3

class FairnessSolver(Solver):
    def __init__(self, nn, nn1, disturb, diff):
        super(FairnessSolver, self).__init__(nn, nn1, disturb, diff)
        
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
            for i in self.nn.nonlinear_neuron[l]: # The initial number of nonlinear neurons which is all neurons in the layer in our case.
                self.network_bool_1[-1].append(z3.Bool("{}_{}_{}".format("b1", l, i)))

            for i in self.nn1.nonlinear_neuron[l]:
                self.network_bool_2[-1].append(z3.Bool("{}_{}_{}".format("b2", l, i)))

        # 2: initialize linear program solver and (real, relu, slack) variables
        self.lp_solver = gp.Model()
        self.lp_solver.params.Method = 4 #?
        
        # the first layer                
        self.net_var_1 = [np.array(self.lp_solver.addVars(self.nn.num_neuron[0], lb = -1* GRB.INFINITY).values())]
        # self.net_var_1 = [np.hstack((net_var_1, netvar1))]
        self.relu_var_1 = [[]]
        self.slack_var_1 = [[]]
        
        # net_var_2 = np.array(self.lp_solver.addVars(7, vtype=GRB.BINARY).values())
        self.net_var_2 = [np.array(self.lp_solver.addVars(self.nn1.num_neuron[0], lb = -1* GRB.INFINITY).values())]
        # self.net_var_2 = [np.hstack((net_var_2, netvar2))]
        self.relu_var_2 = [[]]
        self.slack_var_2 = [[]]
        
        for l in range(1, len(self.nn.num_neuron) - 1):
            self.net_var_1.append(np.array(self.lp_solver.addVars(self.nn.num_neuron[l], lb = -1* GRB.INFINITY).values()))
            self.relu_var_1.append(np.array(self.lp_solver.addVars(self.nn.num_neuron[l]).values()))
            self.slack_var_1.append(np.array(self.lp_solver.addVars(self.nn.num_neuron[l]).values()))
            
            self.net_var_2.append(np.array(self.lp_solver.addVars(self.nn1.num_neuron[l], lb = -1* GRB.INFINITY).values()))
            self.relu_var_2.append(np.array(self.lp_solver.addVars(self.nn1.num_neuron[l]).values()))
            self.slack_var_2.append(np.array(self.lp_solver.addVars(self.nn1.num_neuron[l]).values()))
        

        # the last layer
        self.net_var_1.append(np.array(self.lp_solver.addVars(self.nn.num_neuron[-1], lb = -1* GRB.INFINITY).values()))
        self.relu_var_1.append([])
        self.slack_var_1.append([])
        
        self.net_var_2.append(np.array(self.lp_solver.addVars(self.nn1.num_neuron[-1], lb = -1* GRB.INFINITY).values()))
        self.relu_var_2.append([])
        self.slack_var_2.append([])
        
        self.lp_solver.update()

        # print(self.net_var_1[0].shape,self.net_var_1[1].shape)
        
        # 3: set constraints
        # input layer
        self.lp_solver.addConstr(gp.quicksum(self.net_var_1[0][i] for i in range(5))==1)
        self.lp_solver.addConstr(gp.quicksum(self.net_var_2[0][i] for i in range(5))==1)
        self.lp_solver.addConstr(gp.quicksum(self.net_var_1[0][i+5] for i in range(2))==1)
        self.lp_solver.addConstr(gp.quicksum(self.net_var_2[0][i+5] for i in range(2))==1)

        for i in range(self.nn.num_neuron[0]):
            self.lp_solver.addConstr(self.net_var_1[0][i] >= self.nn.bound_before_activation[0][i,0])
            self.lp_solver.addConstr(self.net_var_1[0][i] <= self.nn.bound_before_activation[0][i,1])
            
            self.lp_solver.addConstr(self.net_var_2[0][i] >= self.nn1.bound_before_activation[0][i,0])
            self.lp_solver.addConstr(self.net_var_2[0][i] <= self.nn1.bound_before_activation[0][i,1])

            self.lp_solver.addConstr(self.net_var_1[0][i] - self.net_var_2[0][i] >= -1 * self.disturb[i])
            self.lp_solver.addConstr(self.net_var_1[0][i] - self.net_var_2[0][i] <= self.disturb[i])
                
            
            # disturb between 2 networks
            # we have two sets of attributes: sensitive and non-sensitive attributes, 
            # can we use the below way to represent the categorical sensitive attributes without disturb parameter
            # we can use the below code to represent continuous sensitive attributes
            # all non-sensitive attributes don't have the below constraint because we will not apply diff parameter on the non-sensitive attributes

        # internal layer
        self.nn.set_necessary_constraint(self.lp_solver, self.net_var_1, self.relu_var_1, self.slack_var_1)
        self.nn.set_neuron_constraint(None, self.lp_solver, self.net_var_1, self.relu_var_1, self.slack_var_1)

        self.nn1.set_necessary_constraint(self.lp_solver, self.net_var_2, self.relu_var_2, self.slack_var_2)
        self.nn1.set_neuron_constraint(None, self.lp_solver, self.net_var_2, self.relu_var_2, self.slack_var_2)
        
        # output layer
        self.nn.set_output_constraint(self.lp_solver, self.net_var_1)
        self.nn1.set_output_constraint(self.lp_solver, self.net_var_2)

        # self.nn.set_output_constraint(self.lp_solver, self.net_var_1)
        # self.nn1.set_output_constraint(self.lp_solver, self.net_var_2)

        # 4: contract bool and contract constraint
        output_layer = len(self.nn.num_neuron) - 1
        
        self.contract_bool = []
        # self.contract_constraint = []
        self.contract_constraint_1 = []

        # out_netvar1 = self.net_var_1[output_layer][0].VarName
        # out_netvar2 = self.net_var_2[output_layer][0].VarName
        
        # out0 = z3.And(z3.Real(out_netvar1) >= self.diff, z3.Real(out_netvar2) <= self.diff + eps)
        # out1 = z3.And(z3.Real(out_netvar1) <= self.diff + eps, z3.Real(out_netvar2) >= self.diff)

        # self.contract_constraint.append(out0)
        # self.contract_constraint.append(out1)

        self.contract_bool = [z3.Bool("contract_{}".format(i)) for i in range(2)]
        self.sat_solver.add(z3.Or(self.contract_bool))

        expr1 = self.net_var_1[output_layer][0] >= self.diff
        expr2 = self.net_var_2[output_layer][0] <= self.diff -0.001
        expr3 = self.net_var_1[output_layer][0] <= self.diff -0.001
        expr4 = self.net_var_2[output_layer][0] >= self.diff

        self.contract_constraint_1.extend([expr1, expr2, expr3, expr4])

        self.lp_solver.update()

    def solve(self):
    # Initialize variables
        iteration = 1
        if not self.done:
            # SMC
            start_idx = 0
            while True:
                print("\nIteration ", iteration)
                solved, start_idx = self.solve_sat(start_idx) ## start_idx represents several contracts that we want to check.
                if solved:
                    conflict = self.check_lp()
                    if conflict == []:
                        break
                    else:
                        self.sat_solver.add(z3.Or(conflict))

                else:
                    break
                
                iteration += 1

        if self.solution is not None:
            print("NeuralNetwork is not safe within {} iteration(s).".format(iteration))
            if self.debug:
                self.print_solution()
            return True
        else:
            print("NeuralNetwork is safe within {} iteration(s).".format(iteration))
            return False

    def solve_sat(self, start_idx):
        """
        Solves SAT problem.
        """
        # Solve the SAT problem and fetch the solution
        for i, b in enumerate(self.contract_bool[start_idx:], start_idx): # instersting
            # print(start_idx)
            # print("index: {}, bool: {}".format(i, b))
            solved = self.sat_solver.check(b) ## Check b means check with this constraint
            if solved == z3.sat:
                # print("Hi!")
                if self.debug:
                    print("sat result: True, model: {}".format(self.sat_solver.model()))
                return True, i # 
        if self.debug:
            print("sat result: False")
        return False, -1
        
    def check_lp(self):
        # Use "DUAL"
        # changed the check_neuron_status function to accept network_bool_1 and network_bool_2 as an input
        neuron_status_1 = self.check_neuron_status(self.network_bool_1, self.nn.nonlinear_neuron) 
        neuron_status_2 = self.check_neuron_status(self.network_bool_2, self.nn1.nonlinear_neuron)
        
        contract_status = self.check_contract_status()
        
        neuron_constraint = []
        contract_constraint = self.set_contract_constraint(contract_status) ## add contract to lp constraint solver
        trivial_constraint = []

        print("neuron_status: {}, {}".format(neuron_status_1, neuron_status_2))
        print("contract_status: {}".format(contract_status))
        while True:

            self.set_lp_objective(neuron_status_1, neuron_status_2)
            solved = self.solve_lp()

            # print(solved)
            
            if (solved):
                ## Solve the original SSF and find counter-examples
                ## Counter-example produced from SSF will be better than reduced-SSF
                
                # doubt: in the case of mnist verification, check_solution returned true, but in this case, 
                # it returns a false so, the code proceeds to calculating the assert_neuron_status_from_model which returns a assertion error
                # because num_assertion is always 0 in our example.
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

        if self.certificate == "IIS" or self.certificate is None:
            for l in range(1, len(self.nn.num_neuron) - 1):
                for i, s in enumerate(neuron_status_1[l]):
                    if s == 0:
                        pos = self.nn.nonlinear_neuron_position(l, i)
                        objective += self.slack_var_1[l][pos] + self.relu_var_1[l][pos]
                
                for i, s in enumerate(neuron_status_2[l]):
                    if s == 0:
                        pos = self.nn.nonlinear_neuron_position(l, i)
                        objective += self.slack_var_2[l][pos] + self.relu_var_2[l][pos]

        elif self.certificate == "DUAL":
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
                        pos = self.nn1.nonlinear_neuron_position(l, i)
                        objective += l * self.slack_var_2[l][pos]  ## sum of slack variables
                    elif s == -1:
                        pos = self.nn1.nonlinear_neuron_position(l, i)
                        objective += l * self.relu_var_2[l][pos]

        else: assert(False)

        self.lp_solver.setObjective(objective)
        self.lp_solver.update()
    
    def check_solution(self, neuron_status_1, neuron_status_2, trivial_constraint):

        if self.certificate == "DUAL":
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
                    pos = self.nn1.nonlinear_neuron_position(l, idx)
                    if status == 1:
                        trivial_constraint.append(self.lp_solver.addConstr(self.slack_var_2[l][pos] == 0))
                    elif status == -1:
                        trivial_constraint.append(self.lp_solver.addConstr(self.relu_var_2[l][pos] == 0))
                    elif status == 0:
                        objective += (self.slack_var_2[l][pos] + self.relu_var_2[l][pos])
                    else: assert(False)

            self.lp_solver.setObjective(objective)
            self.lp_solver.update()
            for v in self.lp_solver.getVars():
                if(v.VarName in ["C0", "C1", "C2", "C3", "C4", "C5", "C6", "C66", "C67","C68", "C69", "C70", "C71", "C72"]):
                    v.vtype = GRB.BINARY
            self.lp_solver.update()
            self.lp_solver.optimize()
            assert(self.lp_solver.Status == 2)
        
        else: 
            assert(self.certificate == "IIS" or self.certificate is None)
        
        # counter-example
        input_data_1 = np.array([b.x for b in self.net_var_1[0]])
        input_data_2 = np.array([b.x for b in self.net_var_2[0]])
        # np.testing.assert_array_equal(input_data_1, input_data_2)
        
        output_1 = self.nn.evaluate(input_data_1)
        output_2 = self.nn1.evaluate(input_data_2)
        # print(output_1, output_2)
        
        target_1 = 1 if output_1 >= 0 else 0
        target_2 = 1 if output_2 >= 0 else 0
        
        print("input data: {}, {}".format(input_data_1, input_data_2))
        print("target: {}, {}".format(target_1, target_2))
        
        for v in self.lp_solver.getVars():
            if(v.VarName in ["C0", "C1", "C2", "C3", "C4", "C5", "C6", "C66", "C67","C68", "C69", "C70", "C71", "C72"]):
                v.vtype = GRB.CONTINUOUS
        
        ## check if the output examples are real counter-examples.
        if target_1 != target_2:
            self.solution = ([input_data_1, input_data_2], [output_1, output_2])
            return True
        else:
            return False
        

    def compute_lp_dual(self, neuron_status_1, neuron_status_2, contract_status):
        # Initialize the conflict_assignments
        conflict = []
        #  if the solver can find a feasible point, remove constraint with zero dual variables
        if self.lp_solver.Status == 2:
            print(self.lp_solver.Status)
            # Find certificate
            for l in range(1, len(self.nn.num_neuron) - 1):
                for idx, status in enumerate(neuron_status_1[l]):
                    # print(self.relu_var_1[l][pos])
                    pos = self.nn.nonlinear_neuron_position(l, idx) # nonlinear_neuron never updates?
                    print(self.relu_var_1[l][pos])
                    if status == 1 and self.slack_var_1[l][pos].RC < 1:
                        conflict.append(z3.Not(self.network_bool_1[l][idx]))
                    elif status == -1 and self.relu_var_1[l][pos].RC < 1:
                        conflict.append(self.network_bool_1[l][idx])
                    #  print("layer: {}, idx: {}, pos: {}".format(l, idx, pos))
                    #  print("dual slack var: {}".format(self.slack_var[l][pos].RC))
                    #  print("dual relu var: {}".format(self.relu_var[l][pos].RC))

                for idx, status in enumerate(neuron_status_2[l]):
                    pos = self.nn1.nonlinear_neuron_position(l, idx)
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
    
    # Non-Linear Neurons are Neurons with neuron status 0
    # What is Neuron Status 0? When Neuron has 0 as its value and is neither positive nor negative

    def assert_neuron_status(self, neuron_status_1, neuron_status_2):
        num_assertion = 0
        num = 1
        
        for l in range(1, len(self.nn.num_neuron) - 1):
            net_var = [self.net_var_1[l][self.nn.nonlinear_neuron_position(l, i)] for i, n in enumerate(neuron_status_1[l])]
            net_var += [self.net_var_2[l][self.nn1.nonlinear_neuron_position(l, i)] for i, n in enumerate(neuron_status_2[l])]
            net_var = np.array(net_var)

            relu_var = [self.relu_var_1[l][self.nn.nonlinear_neuron_position(l, i)].x for i, n in enumerate(neuron_status_1[l])]
            relu_var += [self.relu_var_2[l][self.nn1.nonlinear_neuron_position(l, i)].x for i, n in enumerate(neuron_status_2[l])]
            relu_var = np.array(relu_var)
            
            slack_var = [self.slack_var_1[l][self.nn.nonlinear_neuron_position(l, i)].x for i, n in enumerate(neuron_status_1[l])]
            slack_var += [self.slack_var_2[l][self.nn1.nonlinear_neuron_position(l, i)].x for i, n in enumerate(neuron_status_1[l])]
            slack_var = np.array(slack_var)

            # why is the data array a zero array?
            data = np.minimum(relu_var, slack_var)

            print("data: ", data)
            idx_array = np.argsort(data)[::-1]  ## larger value first, just like PeregriNN
            # print("idx: ", idx_array)

            for idx, pos in enumerate(idx_array):
                if pos > (len(neuron_status_1[l])-1):
                    pos1 = pos - len(neuron_status_2[l])
                    neuron_status = neuron_status_2
                else:
                    pos1 = pos
                    neuron_status = neuron_status_1
                
                if data[pos] > 0 and neuron_status[l][pos1] == 0:
                    # print("Hi!")
                    if net_var[pos].x > 0:
                        neuron_status[l][pos1] = 1
                        #  neuron_status[l][pos] = -1
                    else:
                        neuron_status[l][pos1] = -1
                        #  neuron_status[l][pos] = 1
                    num_assertion += 1
                if num_assertion == num:
                    return False
                
        assert(num_assertion > 0)
        return False