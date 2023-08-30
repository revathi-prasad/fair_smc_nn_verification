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
    parser.add_argument('--network', default="/Users/revathiprasad/Documents/GitHub/smc_nn_verification/data/MNIST/model/net_32.pt", help="path to neural network nnet file")
    parser.add_argument('--image', default="/Users/revathiprasad/Documents/GitHub/smc_nn_verification/data/MNIST/image/train_2.jpg", help="path to image file")
    parser.add_argument('--eps', default=0.5, type = float, help="eps perturbation")
    parser.add_argument('--certificate', '-c', default = "IIS", choices=['Dual', 'IIS'], help="certification")
    args = parser.parse_args()

    image = Image.open(args.image)
    image = np.array(image).reshape((-1))/255.0
    delta = args.eps
    lb = np.maximum(image - delta, 0)
    ub = np.minimum(image + delta, 1)

    nn = NeuralNetwork()
    nn.load_model(args.network)
    #  nn.load_model("data/test/model/test.pt")

    #  must set target before setting bound
    nn.set_target(nn.evaluate(image))
    nn.set_bound(lb, ub)

    #  print(nn.bound_before_activation[-1])
    #  print(nn)
    #  input()
    #  print(np.argmax(nn.evaluate(image)))

    solver = Solver(nn, certificate = args.certificate, debug = False) # "DUAL" "IIS" None
    unsafe = solver.solve()

    if unsafe:
        counterExp, output = solver.solution
        target = np.argmax(output)
        loss = np.sum(np.abs(output - nn.output))
        solver.print_solution()
        print("target: {}".format(target))
        print("loss: {}".format(loss))

