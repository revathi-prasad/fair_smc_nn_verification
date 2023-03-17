#
import argparse
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import signal
import sys

sys.path.append("../")

from neural_network import NeuralNetwork
from fairness_solver import FairnessSolver

def handler(signum, frame):
    raise Exception("TIMEOUT")
signal.signal(signal.SIGALRM, handler)
signal.alarm(6000)
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PeregriNN model checker") 
    parser.add_argument('network',help="path to neural network file")
    parser.add_argument('eps',type = float, help="eps perturbation")
    parser.add_argument('diff',type = float, help="output difference")
    parser.add_argument('--certificate', '-c', default = "DUAL", choices=['Dual', 'IIS'], help="certification")
    args = parser.parse_args()

    image = Image.open(args.image)
    image = np.array(image).reshape((-1))/255.0
    delta = args.eps
    lb = np.maximum(image - delta, 0)
    ub = np.minimum(image + delta, 1)

    nn = NeuralNetwork()
    nn.load_model(args.network)
    nn.set_bound(lb, ub)

    #  print(nn.bound_before_activation[-1])
    #  print(nn)
    #  input()
    #  print(np.argmax(nn.evaluate(image)))

    solver = FairnessSolver(nn, certificate = args.certificate, debug = False) # "DUAL" "IIS" None

    unsafe = solver.solve()
    if unsafe:
        counterExp, output = solver.solution
        solver.print_solution()
# input data


