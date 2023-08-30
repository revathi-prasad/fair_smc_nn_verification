import os, sys
sys.path.insert(0, "{}/../../src".format(os.path.dirname((os.path.realpath(__file__)))))

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from fairness.neural_network import NeuralNetwork
from solver import Solver

image_file = "../../../NeuralNetwork_Verifier/data/MNIST/image/train_2.jpg"
model_name = "../../../NeuralNetwork_Verifier/data/MNIST/model/net_64_32.pt"
#  delta = np.arange(0.04, 0.1, 0.01)
delta = [0.04, 0.05, 0.06, 0.07, 0.08, 0.09]

f, axarr = plt.subplots(3, 3, figsize=(12,12))

image = Image.open(image_file)
axarr[0,0].imshow(image)
axarr[0,0].set_title("original image")
axarr[0,0].tick_params(axis='both', labelsize=0, length = 0)

axarr[0, 1].axis('off')
axarr[0, 2].axis('off')

image = np.array(image).reshape((-1))/255.0

for i, d in enumerate(delta):
    lb = np.maximum(image - d, 0)
    ub = np.minimum(image + d, 1)

    nn = NeuralNetwork()
    nn.load_model(model_name)

    # must set target before setting bound
    nn.set_target(nn.evaluate(image))
    nn.set_bound(lb, ub)

    solver = Solver(nn, certificate = "DUAL") # "DUAL" "IIS" None
    unsafe = solver.solve()
    assert(unsafe)
    counterExp, output = solver.solution
    counterExp = counterExp.reshape((28,28))
    target = np.argmax(output)
    loss = np.sum(np.abs(output - nn.output))
    #  print("target: {}".format(target))
    axarr[i // 3 + 1, i % 3].imshow(counterExp)
    axarr[i // 3 + 1, i % 3].set_title("Delta: {}\nprediction: {}\nloss: {:.2}".format(d, target, loss))
    axarr[i // 3 + 1, i % 3].tick_params(axis='both', labelsize=0, length = 0)

plt.tight_layout()
#  plt.show()
plt.savefig("../Figure_counterexample.jpg")

