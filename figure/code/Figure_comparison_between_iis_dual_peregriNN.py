import matplotlib.pyplot as plt
import matplotlib
import numpy as np

dataDict = {}
data = []

TIMEOUT = 6000
def extract(s):
    s = s.strip()
    s = s.split(',')
    assert(len(s) == 6)
    return s[0], s[1], float(s[2].strip()), float(s[3].strip()), int(s[4].strip())

with open("../../memocode_iis_step_2.csv", "r") as f:
    next(f)
    for line in f:
        model, image, delta, time, iteration = extract(line)
        #  print(model, image, delta, time, iteration)
        #  input()
        assert((model, image, delta) not in dataDict)
        dataDict[(model, image, delta)] = len(data)
        data.append([])
        data[-1].extend([time, iteration])


with open("../../memocode_dual_step_2.csv", "r") as f:
    next(f)
    for line in f:
        model, image, delta, time, iteration = extract(line)
        #  print(model, image, delta, time, iteration)
        #  input()
        assert((model, image, delta) in dataDict)
        index = dataDict[(model, image, delta)]
        data[index].extend([time, iteration])

#  print(dataDict)
#  print(data)
#  input()

with open("../../peregriNN.csv", "r") as f:
    next(f)
    for line in f:
        model, image, delta, time, iteration = extract(line)
        #  print(model, image, delta, time, iteration)
        #  input()
        assert((model, image, delta) in dataDict)
        index = dataDict[(model, image, delta)]
        data[index].extend([time, iteration])

#  print(dataDict)
#  print(data)
#  input()


data = np.array(data, dtype = np.float32)
max_iteration = max(np.max(data[:, 1]), np.max(data[:, 3]))

print("IIS are able to solve {} instances".format(np.sum(data[:, 0] < 6000)))
print("Dual are able to solve {} instances".format(np.sum(data[:, 2] < 6000)))
print("PeregriNN are able to solve {} instances".format(np.sum(data[:, 4] < 6000)))
#  input()

data[data[:, 0] >= 6000, 0] = 6000
data[data[:, 0] >= 6000, 1] = max_iteration
data[data[:, 2] >= 6000, 2] = 6000
data[data[:, 2] >= 6000, 3] = max_iteration
data[data[:, 4] >= 6000, 4] = 6000
#  print(dataDict)
#  print(data)
#  print(data.shape)
#  input()

def compare(data):
    winCount = 0
    loseCount = 0
    evenCount = 0
    for i in data:
        if i[0] < i[1]:
            winCount = winCount + 1
        elif i[0] > i[1]:
            loseCount = loseCount + 1
        else:
            evenCount = evenCount + 1

    print("win count: {}".format(winCount))
    print("lose count: {}".format(loseCount))
    print("even count: {}".format(evenCount))
    #  input()


fig, axs = plt.subplots(1,3,figsize=(20,6))
##############################
#  time                      #
##############################
index = [2, 4]
plot_data = data[:, [index[0], index[1]]]
compare(plot_data)

#  print(plot_data)
#  input()

minSize = np.min(plot_data) - 0.1
maxSize = np.max(plot_data) + 0.1
#  print(minSize)
#  print(maxSize)
#  input()


axs[0].grid(True)
axs[0].scatter(plot_data[:, 0], plot_data[:, 1], s=30, label = "Time", facecolors='none', edgecolors='r', alpha = 1)
axs[0].plot([minSize, maxSize], [minSize, maxSize], ls="--", c=".3", alpha = .3)

axs[0].set_xlim(minSize, maxSize)
axs[0].set_ylim(minSize, maxSize)
axs[0].xaxis.set_tick_params(labelsize=10)
axs[0].yaxis.set_tick_params(labelsize=10)
axs[0].set_xlabel('Runtime with Enhanced SMC-Based Method [s]', fontsize=14)
axs[0].set_ylabel('Runtime with state-of-the-art tool [s]', fontsize=14)
axs[0].set_xscale("log")
axs[0].set_yscale("log")

axs[0].set_title("(a)", y = -0.15)

##############################
#  time                      #
##############################

index = [0, 2]
plot_data = data[:, [index[0], index[1]]]

compare(plot_data)

#  print(plot_data)
#  input()

minSize = np.min(plot_data) - 0.1
maxSize = np.max(plot_data) + 0.1
#  print(minSize)
#  print(maxSize)
#  input()


axs[1].grid(True)
axs[1].scatter(plot_data[:, 1], plot_data[:, 0], s=30, label = "Time", facecolors='none', edgecolors='r', alpha = 1)
axs[1].plot([minSize, maxSize], [minSize, maxSize], ls="--", c=".3", alpha = .3)

axs[1].set_xlim(minSize, maxSize)
axs[1].set_ylim(minSize, maxSize)
axs[1].xaxis.set_tick_params(labelsize=10)
axs[1].yaxis.set_tick_params(labelsize=10)
axs[1].set_xlabel('Time consumed with dual certificate', fontsize=14)
axs[1].set_ylabel('Time consumed with iis certificate', fontsize=14)
axs[1].set_xscale("log")
axs[1].set_yscale("log")

axs[1].set_title("(b)", y = -0.15)

##############################
#  iteration                 #
##############################

index = [1, 3]
plot_data = data[:, [index[0], index[1]]]

compare(plot_data)

#  print(plot_data)
#  input()

minSize = np.min(plot_data) - 0.1
maxSize = np.max(plot_data) + 0.1
#  print(minSize)
#  print(maxSize)
#  input()
#
axs[2].grid(True)
axs[2].scatter(plot_data[:, 1], plot_data[:, 0], s=30, label = "Iteration", facecolors='none', edgecolors='r', alpha = 1)
axs[2].plot([minSize, maxSize], [minSize, maxSize], ls="--", c=".3", alpha = .3)
#
axs[2].set_xlim(minSize, maxSize)
axs[2].set_ylim(minSize, maxSize)
axs[2].xaxis.set_tick_params(labelsize=10)
axs[2].yaxis.set_tick_params(labelsize=10)
axs[2].set_xlabel('#iteration of Algorithm with dual certificate', fontsize=14)
axs[2].set_ylabel('#iteration of Algorithm with iis certificate', fontsize=14)
axs[2].set_xscale("log")
axs[2].set_yscale("log")
#
axs[2].set_title("(c)", y = -0.15)


fig.tight_layout() 
plt.savefig("../Figure_comparison_between_iis_dual_peregriNN.svg",bbox_inches='tight')
#  plt.show()

