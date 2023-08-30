import argparse
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import signal

from neural_network import NeuralNetwork
from solver import Solver

def handler(signum, frame):
    raise Exception("TIMEOUT")
signal.signal(signal.SIGALRM, handler)
signal.alarm(6000)
if __name__ == "__main__":

    # arguments management
    parser = argparse.ArgumentParser(description="PeregriNN model checker") 
    parser.add_argument('--network',help="path to neural network nnet file")
    parser.add_argument('--pos',type = float, help="position")
    parser.add_argument('--v',type = float, help="velocity")
    parser.add_argument('--eps',type = float, help="eps perturbation")
    args = parser.parse_args()

    #  args.pos = 0.23245162197379604
    #  args.v = 0.041249978631393396
    #  args.eps = 0.6900000000000004

    input_data = np.array([args.pos, args.v])
    delta = args.eps
    lb = np.array([args.pos - delta, args.v])
    ub = np.array([0.6, args.v])

    nn = NeuralNetwork()
    nn.load_model(args.network)

    # must set target before setting bound
    nn.set_target(nn.evaluate(input_data))
    nn.set_bound(lb, ub)

    #  print(nn.bound_before_activation[-1])
    #  input()
    #  print(nn)
    #  input()
    #  print(np.argmax(nn.evaluate(image)))

    #  solver = Solver(nn, certificate = "DUAL") # "DUAL" "IIS" None
    solver = Solver(nn, certificate = "IIS") # "DUAL" "IIS" None

    unsafe = solver.solve()
    if unsafe:
        counterExp, output = solver.solution
        target = np.argmax(output)
        loss = np.sum(np.abs(output - nn.output))
        #  solver.print_solution()
        print("target: {}".format(target))
        print("loss: {}".format(loss))

