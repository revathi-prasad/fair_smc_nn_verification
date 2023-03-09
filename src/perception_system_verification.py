# Mountain Car Perception System Verification
import gurobipy as gp
from gurobipy import GRB
import numpy as np
import random 
import matplotlib.pyplot as plt
import gym
import time
from tensorflow.keras.models import load_model
import tensorflow as tf
from PIL import Image
import imageio
import os

random.seed(108)

env = gym.make('MountainCar-v0', render_mode="rgb_array")
dqnmodel = load_model('../data/MountainCar/MCDQN.h5')
backgroundImage = imageio.imread('../data/MountainCar/Background.jpg')

def convertBuffertoImage(img):
    image = 0.2989 * img[:,:,0] + 0.5870 * img[:,:,1] + 0.1140 * img[:,:,2];
    #plt.imshow(image);
    return image

def EstimatePosition(img):
    image = convertBuffertoImage(img);
    backgroundIm = convertBuffertoImage(backgroundImage)
    removedBG = backgroundIm - image;
    #plt.imshow(removedBG)
    positionVector = np.sum(removedBG, axis = 0)
    #plt.plot(positionVector)
    peak = np.argmax(positionVector)
    positionEstimate = 0.003 * peak - 1.2; #see OpenAi gym's docs for the numbers.
    return positionEstimate;

##set the environment and get the initial states.
trajectory = []
trueStates = []
observedStates = []
state = env.reset()[0]
trueStates.append(state[0])
for i in range(0, 200):
    image = env.render()
    estimatedPosition = EstimatePosition(image);
    observedStates.append(estimatedPosition)
    bestAction = np.argmax(dqnmodel.predict(tf.convert_to_tensor([state])))
    state_, reward, done, _, _ = env.step(bestAction)
    state = state_
    if i < 199:
        trueStates.append(state[0])
        trajectory.append(state)
env.close()   

# Idea: Use the Gurobi solver to verify that, at every instance in the episode, the difference
# in the estimated state and the true state does not exceed a set perturbation threshold.

Checker = gp.Model()
Checker.params.OutputFlag = 0
true_state = Checker.addVars(200, name="state")
estimated_state = Checker.addVars(200, name="estimated_state")

Checker.addConstrs((true_state[i] == trueStates[i]) for i in range(200))
Checker.addConstrs((estimated_state[i] == observedStates[i]) for i in range(200))

delta = 0.08 #robustness threshold, obtained from the neural net verification
Checker.addConstrs((true_state[i] - estimated_state[i] >= -1 * delta) for i in range(200))
Checker.addConstrs((true_state[i] - estimated_state[i] <= delta) for i in range(200))

start = time.time()
Checker.update()
Checker.optimize()
end = time.time()

perception_time = end - start
print("Perception Contract Verification", perception_time)
print(Checker.Status)
input()

# DQN Verification

def getIteration():
    with open("../log/log.out", "r") as f:
        for s in f:
            s = s.strip()
            #  print(s)
            if (s.startswith("NeuralNetwork is safe")):
                s = s.split(' ')
                #  print(s)
                #  input()
                return int(s[4])
            elif (s.startswith("NeuralNetwork is not safe")):
                s = s.split(' ')
                #  print(s)
                #  input()
                return int(s[5])
    return 0

def getResult():
    with open("../log/log.out", "r") as f:
        for s in f:
            s = s.strip()
            #  print(s)
            #  print(s.split())
            if s.startswith("NeuralNetwork is safe") or (len(s.split()) > 3 and s.split()[2] == 'safe'):
                return "Safe"
            elif s.startswith("NeuralNetwork is not safe") or (len(s.split()) > 3 and s.split()[2] == 'unsafe'):
                return "Unsafe"
    return "Unknown"

command = "python3 mountaincar_verification.py"
delta = 0.08
model = "../data/MountainCar/MCDQN.h5"

start = time.time()

for state in trajectory:
    os.system("/usr/bin/time -p -o ../log/time.out {} {} {} {} {} > ../log/log.out".format(command, model, state[0], state[1], delta))
    
    iteration = getIteration()
    result = getResult()

    output_data = [state, delta, iteration, result]
    output = ", ".join(["{}"] * len(output_data)) + "\n"

    print(output.format(*output_data))
    
end = time.time()
controller_time = end - start
print("Controller Verification", controller_time)

print("Total Time", (perception_time + controller_time))

