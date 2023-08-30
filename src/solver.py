import gurobipy as gp
from gurobipy import GRB
import numpy as np
import z3
from neural_network import NeuralNetwork

class Solver:
    __slots__ = ('nn', 'certificate', 'classification_contract', 'loss_contract', 'done', 'solution', 'verbose', 'debug'
            , 'sat_solver', 'network_bool', 'contract_bool', 'contract_constraint', 'lp_solver', 'net_var', 'relu_var', 'slack_var')
    CLASSIFICATION_CONTRACT = True
    LOSS_CONTRACT           = False
    LOSS_BOUND              = 0.5

    def __init__(self, nn, nn1, disturb, diff, certificate = "DUAL", verbose=False, debug = False):
    # def __init__(self, nn, certificate = None, verbose=False, debug = False):
        """
        Constructor method
        """
        # changed this method and added disturb and diff from child class. But this solver can't be used as it is for 
        # mnist and other verification methods. disturb, and diff needs to be commented out

        assert(certificate in ("IIS", "DUAL", None))
        self.nn                      = nn
        self.nn1                     = nn1
        self.certificate             = certificate
        self.disturb                 = disturb
        self.diff                    = diff
        self.classification_contract = self.CLASSIFICATION_CONTRACT
        self.loss_contract           = self.LOSS_CONTRACT
        self.done                    = False
        self.solution                = None

        self.verbose                 = verbose
        self.debug                   = debug

        #  Attribute
        #  self.sat_solver
        #  self.network_bool
        #  self.contract_bool
        #  self.contract_constraint
        #
        #  self.lp_solver
        #  self.net_var
        #  self.relu_var
        #  self.slack_var
        self.init()

    def init(self):
        """
        Internal construction method: return True if the network is already safe
        """
        #  Early detection of trivial case
        if not self.loss_contract and not self.classification_contract:
            self.done = True
            return
        elif not self.loss_contract and self.classification_contract:
            output_layer = len(self.nn.num_neuron) - 1
            mask = self.nn.bound_before_activation[output_layer][:,1] > self.nn.bound_before_activation[output_layer][self.nn.target,0]
            mask[self.nn.target] = False
            if not np.any(mask):
                self.done = True
                return
        else:
            assert(self.loss_contract)


        # 1 Initialize sat solvers and bool variables (variables to used in sat solvers)
        #  self.sat_solver = z3.Optimize()
        self.sat_solver = z3.Solver()
        
        self.network_bool = [[]] # input layer

        for l in range(1, len(self.nn.num_neuron)-1): # internal layers
            self.network_bool.append([])
            for i in self.nn.nonlinear_neuron[l]: # The number of nonlinear neurons
                self.network_bool[-1].append(z3.Bool("{}_{}".format(l, i)))

        #  print(self.nn.num_neuron)
        #  print(self.nn.nonlinear_neuron)
        #  print(self.network_bool)

        # 2 Initialize linear program solver and (real, relu, slack) variables
        self.lp_solver = gp.Model()
        if not self.verbose:
            self.lp_solver.params.OutputFlag = 0
        #  self.lp_solver.params.DualReductions = 0
        self.lp_solver.params.Method = 4

        self.net_var = [np.array(self.lp_solver.addVars(self.nn.num_neuron[0], lb = -1* GRB.INFINITY).values())]
        self.relu_var = [[]]
        self.slack_var = [[]]

        for l in range(1, len(self.nn.num_neuron) - 1):
            self.net_var.append(np.array(self.lp_solver.addVars(self.nn.num_neuron[l], lb = -1* GRB.INFINITY).values()))
            self.relu_var.append(np.array(self.lp_solver.addVars(self.nn.num_neuron[l]).values()))
            self.slack_var.append(np.array(self.lp_solver.addVars(self.nn.num_neuron[l]).values()))

        self.net_var.append(np.array(self.lp_solver.addVars(self.nn.num_neuron[-1], lb = -1* GRB.INFINITY).values()))
        self.relu_var.append([])
        self.slack_var.append([])
        self.lp_solver.update()

        #print(self.net_var)
        #print(self.relu_var)
        #print(self.slack_var)
        #input()

        # Set input linear constraint
        for i in range(self.nn.num_neuron[0]):
            self.lp_solver.addConstr(self.net_var[0][i] >= self.nn.bound_before_activation[0][i,0])
            self.lp_solver.addConstr(self.net_var[0][i] <= self.nn.bound_before_activation[0][i,1])
        #  self.lp_solver.write("solver.lp")
        #  print("write after setting input constraints")
        #  input()

        # Set internal linear constraint
        self.nn.set_necessary_constraint(self.lp_solver, self.net_var, self.relu_var, self.slack_var)
        self.nn.set_neuron_constraint(None, self.lp_solver, self.net_var, self.relu_var, self.slack_var)
        #  self.lp_solver.write("solver.lp")
        #  print("write after setting internal constraints")
        #  input()

        # Set output linear constraint
        self.nn.set_output_constraint(self.lp_solver, self.net_var)
        #  self.lp_solver.write("solver.lp")
        #  print("write after setting output constraints")
        #  input()

        #  3. set the contract bool and contract constraint
        output_layer = len(self.nn.num_neuron) - 1

        self.contract_bool = []
        self.contract_constraint = []
        if self.classification_contract:
            self.contract_constraint.extend(self.nn.set_output_constract_constraint(self.lp_solver, self.net_var))
        if self.loss_contract:
            self.contract_constraint.extend(self.nn.set_loss_constract_constraint(self.lp_solver, self.net_var, self.LOSS_BOUND))
        
        assert(self.contract_constraint)

        self.contract_bool = [z3.Bool("contract_{}".format(i)) for i in range(len(self.contract_constraint))]

        self.sat_solver.add(z3.Or(self.contract_bool))

        self.lp_solver.update()
        # print(self.sat_solver.assertions())

        #if self.debug:
        # print(self.network_bool)
        #print(self.contract_bool)
            #print(self.contract_constraint)
            #print(self.sat_solver.assertions())
            #input()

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
                        #print(conflict)
                    #  print(self.sat_solver.assertions())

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
            solved = self.sat_solver.check(b) ## Check b means check with this constraint
            if solved == z3.sat:
                if self.debug:
                    print("sat result: True, model: {}".format(self.sat_solver.model()))
                return True, i # 
        if self.debug:
            print("sat result: False")
        return False, -1

    def check_lp(self):
        """
        Find IIS conflict for lp solver
        """
        #  initialize neuron status for two version
        #  1. statuses are all nondeterminate
        #  2. statuses are according to the model   (now we use this version)

        #  check boolean
        #  neuron_status = [np.zeros(len(n)) for n in self.nn.nonlinear_neuron[:-1]]                            # version 1
        neuron_status = self.check_neuron_status(self.network_bool, self.nn.nonlinear_neuron)   ## check bool variables based on results from sat solver   # version 2
        contract_status = self.check_contract_status()
        # print("neuron_status: {}".format(neuron_status))
        # print("contract_status: {}".format(contract_status))

        neuron_constraint = []
        contract_constraint = self.set_contract_constraint(contract_status) ## add constract lp constraint if 
        trivial_constraint = []

        #  assert_neuron_status_from_model = self.assert_neuron_status(True, neuron_status)    # version 1
        assert_neuron_status_from_model = False                                             # version 2

        #  print(neuron_status)
        #  print(contract_status)
        #  input()

        # set the constraint for the output
        if self.debug:
            print("contract_status: {}".format(contract_status))
            print("contract_constraint: {}".format(contract_constraint))
            self.lp_solver.write("solver.lp")
            print("write after setting contract constraint")
            input()

        while True:
            if self.debug:
                print("neuron_status: {}".format(neuron_status))
                print("non nonlinear_neuron: {}".format(self.nn.nonlinear_neuron))
                print("contract_status: {}".format(contract_status))
                input()
            #  print("neuron_status: {}".format(neuron_status))
            #  print("non nonlinear_neuron: {}".format(self.nn.nonlinear_neuron))
            #  print("contract_status: {}".format(contract_status))
            #  input()

            if self.certificate == "IIS" or self.certificate is None:
                neuron_constraint = self.set_lp_constraint_iis_normal(neuron_status)
                if self.debug:
                    print("neuron_constraint: {}".format(neuron_constraint))
                    self.lp_solver.write("solver.lp")
                    print("write after setting constraint")
                    input()
            else: assert(self.certificate == "DUAL")

            self.set_lp_objective(neuron_status)
            if self.debug:
                self.lp_solver.write("solver.lp")
                print("write after setting objective")
                input()

            solved = self.solve_lp()
            #  if (self.debug):
            #  self.analysis(neuron_status)

            if (solved):
                ## Solve the original SSF and find counter-examples
                ## Counter-example produced from SSF will be better than reduced-SSF
                checked = self.check_solution(neuron_status, trivial_constraint)
                if checked:
                    self.remove_lp_constraint(neuron_constraint, contract_constraint, trivial_constraint)
                    return []

            else:
                if self.certificate == "IIS":
                    conflict = self.compute_lp_iis(neuron_status, contract_status, neuron_constraint, contract_constraint)
                elif self.certificate == "DUAL":
                    conflict = self.compute_lp_dual(neuron_status, contract_status)
                elif self.certificate is None:
                    conflict = self.compute_lp_normal(neuron_status, contract_status)
                else: assert(False)

                self.remove_lp_constraint(neuron_constraint, contract_constraint, trivial_constraint)
                return conflict
            
            ###
            assert_neuron_status_from_model = self.assert_neuron_status(assert_neuron_status_from_model, neuron_status)
            self.remove_lp_constraint(neuron_constraint, [], trivial_constraint)

    def check_neuron_status(self, network_b, nonlinear_neuron):
        model = self.sat_solver.model() # get results of set solver

        neuron_status = [np.zeros(len(n), dtype = int) for n in nonlinear_neuron[:-1]]
        
        # print(network_b)
        
        for layer, network_bool in enumerate(network_b):
            for i, b in enumerate(network_bool):
                if model[b] is None: # network_boolean variables (Non-Linear, Positive, Negative)
                    neuron_status[layer][i] = 0
                elif model[b]:
                    neuron_status[layer][i] = 1
                elif not model[b]:
                    neuron_status[layer][i] = -1
                else: assert(False)
        return neuron_status

    def check_contract_status(self):
        model = self.sat_solver.model()
        contract_status = np.zeros(len(self.contract_bool), dtype = int)
        for i, b in enumerate(self.contract_bool):
            if model[b] is None:
                contract_status[i] = 0
            elif model[b]:
                contract_status[i] = 1
            elif not model[b]:
                contract_status[i] = -1
            else: assert(False)
        return contract_status

    # changed this part
    def set_contract_constraint(self, contract_status):
        contract_constraint = []
        print(contract_status)
        for i, s in enumerate(contract_status):
            if s == 1:
                # print(i)
                if i == 0:
                    for j in range(2):
                        contract_constraint.append(self.lp_solver.addConstr(self.contract_constraint_1[j+i]))
                else:
                    for j in range(2):
                        contract_constraint.append(self.lp_solver.addConstr(self.contract_constraint_1[j+i+1]))
        self.lp_solver.update()
        print("contract_constraint: ",contract_constraint)
        return contract_constraint

    def assert_neuron_status(self, assert_neuron_status_from_model, neuron_status):
        num_assertion = 0
        if assert_neuron_status_from_model: #ignore this part
            num = 3
            model = self.sat_solver.model()

            for layer, bool_var in enumerate(self.network_bool):
                for i, b in enumerate(bool_var):
                    if neuron_status[layer][i] == 0:
                        if model[b] is not None and model[b]:
                            neuron_status[layer][i] = 1
                            num_assertion += 1
                        elif model[b] is not None and not model[b]:
                            neuron_status[layer][i] = -1
                            num_assertion += 1
                        else: assert(model[b] is None)

                    if num_assertion == num:
                        return True
            return False
        else:
            num = 1
            for l in range(1, len(self.nn.num_neuron) - 1):
                net_var = np.array([self.net_var[l][self.nn.nonlinear_neuron_position(l, i)] for i, n in enumerate(neuron_status[l])])
                relu_var = np.array([self.relu_var[l][self.nn.nonlinear_neuron_position(l, i)].x for i, n in enumerate(neuron_status[l])])
                slack_var = np.array([self.slack_var[l][self.nn.nonlinear_neuron_position(l, i)].x for i, n in enumerate(neuron_status[l])])
                data = np.minimum(relu_var, slack_var)
                idx_array = np.argsort(data)[::-1]  ## larger value first, just like PeregriNN
                #  idx_array = np.arange(len(data))
                #  print(l)
                #  print(neuron_status)
                #  print(relu_var)
                #  print(slack_var)
                #  print(data)
                #  print(idx_array)
                #  print(neuron_status[l])
                #  input()
                for idx, pos in enumerate(idx_array):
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

                #  print(neuron_status[l])
                #  print(num_assertion)
                #  input()
            assert(num_assertion > 0)
            return False

    def set_lp_constraint_iis_normal(self, neuron_status):
        neuron_constraint, _ = self.nn.set_neuron_constraint(neuron_status, self.lp_solver, self.net_var, self.relu_var, self.slack_var, False)

        return neuron_constraint

    def set_lp_objective(self, neuron_status):
        objective = gp.LinExpr()
        if self.certificate == "IIS" or self.certificate is None:
            for l in range(1, len(self.nn.num_neuron) - 1):
                for idx, status in enumerate(neuron_status[l]):
                    if status == 0:
                        pos = self.nn.nonlinear_neuron_position(l, idx)
                        objective += self.slack_var[l][pos] + self.relu_var[l][pos]
        elif self.certificate == "DUAL":
            for l in range(1, len(self.nn.num_neuron) - 1):
                for i, s in enumerate(neuron_status[l]):
                    if s == 1:
                        pos = self.nn.nonlinear_neuron_position(l, i)
                        objective += l * self.slack_var[l][pos]  ## sum of slack variables
                    elif s == -1:
                        pos = self.nn.nonlinear_neuron_position(l, i)
                        objective += l * self.relu_var[l][pos]

        else: assert(False)
        self.lp_solver.setObjective(objective)
        self.lp_solver.update()

    def solve_lp(self):
        """
        Solves main convex problem.
        """
        # Solve the convex problem
        self.lp_solver.optimize()
        # self.lp_solver.write("/Users/revathiprasad/Documents/GitHub/smc_nn_verification/src/model_mnist.mps")

        self.lp_solver.write("solver.lp")
        print("write")

        if self.debug:
            self.lp_solver.write("solver.lp")
            print("write")
            print("status: {}".format(self.lp_solver.Status))
            if self.lp_solver.Status == 2:
                print("optimal value: {}".format(self.lp_solver.objVal))
            input()

        if self.certificate == "IIS" or self.certificate is None:
            # print("Hi!")
            return self.lp_solver.Status == 2
        elif self.certificate == "DUAL":
            # print("Hi!")
            return self.lp_solver.Status == 2 and self.lp_solver.objVal == 0
        else: 
            assert(False)

    ##
    def check_solution(self, neuron_status, trivial_constraint):
        if self.certificate == "DUAL":

            objective = gp.LinExpr()
            for l in range(1, len(self.nn.num_neuron) - 1):
                for idx, status in enumerate(neuron_status[l]):
                    pos = self.nn.nonlinear_neuron_position(l, idx)
                    if status == 1:
                        trivial_constraint.append(self.lp_solver.addConstr(self.slack_var[l][pos] == 0))
                    elif status == -1:
                        trivial_constraint.append(self.lp_solver.addConstr(self.relu_var[l][pos] == 0))
                    elif status == 0:
                        objective += (self.slack_var[l][pos] + self.relu_var[l][pos])
                    else: assert(False)
            self.lp_solver.setObjective(objective)
            self.lp_solver.update()
            self.lp_solver.optimize()
            assert(self.lp_solver.Status == 2)
            if self.debug:
                self.lp_solver.write("solver.lp")
                print("write while checking solution")
                print("status: {}".format(self.lp_solver.Status))
                print("optimal value: {}".format(self.lp_solver.objVal))
                input()
        else: assert(self.certificate == "IIS" or self.certificate is None)

        input_data = np.array([b.x for b in self.net_var[0]])
        output = self.nn.evaluate(input_data)
        target = np.argmax(output)
        loss = np.sum(np.abs(output - self.nn.output))
        #  print("input data: {}".format(input_data))
        #  print("output: {}".format(output))
        #  print("target: {}".format(target))
        #  print("loss: {}".format(loss))
        #  if self.debug:
        #      print("input data: {}".format(input_data))
        #      for v in self.net_var:
        #          data = np.array([b.x for b in v])
        #          print("data: {}".format(data))
        #      print("target: {}".format(self.nn.evaluate(input_data)))
        #      input()

        ## check if the output examples are real counter-examples.
        if self.classification_contract and target != self.nn.target:
            self.solution = (input_data, output)
            return True
        elif self.loss_contract and loss > self.LOSS_BOUND:
            self.solution = (input_data, output)
            return True
        else:
            return False

    def compute_lp_iis(self, neuron_status, contract_status, neuron_constraint, contract_constraint):
        """
        Find conflicting assignments associated with the lowest slack.
        """
        # Initialize the conflict_assignments
        conflict = []
        # Find IIS
        self.lp_solver.computeIIS()
        for l in range(1, len(self.nn.num_neuron) - 1):
            for idx, status in enumerate(neuron_status[l]):
                if status == 1 and neuron_constraint[l][idx][0].getAttr(GRB.Attr.IISConstr) == 1:
                    conflict.append(z3.Not(self.network_bool[l][idx]))
                elif status == -1 and neuron_constraint[l][idx][0].getAttr(GRB.Attr.IISConstr) == 1:
                    conflict.append(self.network_bool[l][idx])

        idx_array = np.where(contract_status == 1)[0]
        #  print(output_status)
        #  print(self.output_idx)
        #  print(contract_constraint)
        #  print(idx_array)
        #  input()
        for idx, pos in enumerate(idx_array):
            if contract_constraint[idx].getAttr(GRB.Attr.IISConstr) == 1:
                conflict.append(z3.Not(self.contract_bool[pos]))
        if self.debug:
            print("conflict: {}".format(conflict))
        return conflict

    def compute_lp_dual(self, neuron_status, contract_status):
        """
        Find conflicting assignments associated with the lowest slack.
        """
        # Initialize the conflict_assignments
        conflict = []
        #  if the solver can find a feasible point, remove constraint with zero dual variables
        if self.lp_solver.Status == 2:
            # Find certificate
            for l in range(1, len(self.nn.num_neuron) - 1):
                for idx, status in enumerate(neuron_status[l]):
                    pos = self.nn.nonlinear_neuron_position(l, idx)
                    if status == 1 and self.slack_var[l][pos].RC < 1:
                        conflict.append(z3.Not(self.network_bool[l][idx]))
                    elif status == -1 and self.relu_var[l][pos].RC < 1:
                        conflict.append(self.network_bool[l][idx])
                    #  print("layer: {}, idx: {}, pos: {}".format(l, idx, pos))
                    #  print("dual slack var: {}".format(self.slack_var[l][pos].RC))
                    #  print("dual relu var: {}".format(self.relu_var[l][pos].RC))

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

    def compute_lp_normal(self, neuron_status, contract_status):
        """
        Find conflicting assignments associated with the lowest slack.
        """
        # Initialize the conflict_assignments
        conflict = []
        # Find All conflicted constraints
        for l in range(1, len(self.nn.num_neuron) - 1):
            for idx, status in enumerate(neuron_status[l]):
                if status == 1:
                    conflict.append(z3.Not(self.network_bool[l][idx]))
                elif status == -1:
                    conflict.append(self.network_bool[l][idx])

        for idx, status in enumerate(contract_status):
            if status == 1:
                conflict.append(z3.Not(self.contract_bool[idx]))
        #  if self.debug:
        #  print("conflict: {}".format(conflict))
        return conflict

    def remove_lp_constraint(self, neuron_constraint, contract_constraint, trivial_constraint):
        # remove all constraints
        for constraints in neuron_constraint:
            for constraint in constraints:
                for c in constraint:
                    if c is not None:
                        self.lp_solver.remove(c)
        for c in contract_constraint:
            self.lp_solver.remove(c)
        for c in trivial_constraint:
            self.lp_solver.remove(c)
        neuron_constraint, output_constraint, trivial_constraint = [], [], []
        #  self.lp_solver.write("solver.lp")
        #  print("write after remove constraint")
        #  input()

    def analysis(self, neuron_status):
        for l in range(1, len(self.nn.num_neuron) - 1):
            net_var = np.array([self.net_var[l][self.nn.nonlinear_neuron_position(l, i)] for i, n in enumerate(neuron_status[l])])
            relu_var = np.array([self.relu_var[l][self.nn.nonlinear_neuron_position(l, i)].x for i, n in enumerate(neuron_status[l])])
            slack_var = np.array([self.slack_var[l][self.nn.nonlinear_neuron_position(l, i)].x for i, n in enumerate(neuron_status[l])])
            data = np.minimum(relu_var, slack_var)
            print("layer: {}".format(l))
            print("net var: {}".format(net_var))
            print("relu var: {}".format(relu_var))
            print("slack var: {}".format(slack_var))
            print("minimum: {}".format(data))
            input()

    def print_solution(self):
        print("conflict data: {}".format(self.solution[0]))
        print("conflict output: {}".format(self.solution[1]))
        print("actual output 1: {}".format(1 if self.nn.evaluate(self.solution[0][0])>=0 else 0))
        print("actual output 2: {}".format(1 if self.nn.evaluate(self.solution[0][1])>=0 else 0))
        print()

    def show_solution(self, size = (28,28)):
        image = self.solution[0].reshape(size)
        self.show_image(image)

    def show_image(self, image):
        import matplotlib.pyplot as plt
        plt.imshow(image)
        plt.show()

# if __name__ == "__main__":
#     from PIL import Image
#     image = Image.open("/Users/revathiprasad/Documents/GitHub/smc_nn_verification/data/test/image/image_1.jpg")
#     image = np.array(image).reshape((-1))/255.0
#     delta = 0.35
#     lb = np.maximum(image - delta, 0)
#     ub = np.minimum(image + delta, 1)

#     nn = NeuralNetwork()

#     nn.load_model("/Users/revathiprasad/Documents/GitHub/smc_nn_verification/data/test/model/test_trivial.pt")

#     target = np.argmax(nn.evaluate(image))
#     nn.set_target(target)

#     nn.set_bound(lb, ub)

#     solver = Solver(nn)
#     solver.init()
#     solver.solve()
