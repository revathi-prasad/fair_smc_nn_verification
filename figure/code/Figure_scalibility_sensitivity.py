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
    return s[0].strip(), s[1].strip(), float(s[2].strip()), float(s[3].strip()), int(s[4].strip())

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

#  print(dataDict)
#  print(data)
#  input()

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

data = np.array(data, dtype = np.float32)
max_iteration = max(np.max(data[:, 1]), np.max(data[:, 3]))
data[data[:, 0] >= 6000, 0] = 6000
data[data[:, 0] >= 6000, 1] = max_iteration
data[data[:, 2] >= 6000, 2] = 6000
data[data[:, 2] >= 6000, 3] = max_iteration
#  print(dataDict)
#  print(data)
#  print(data.shape)
#  input()


delta = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08]
fig, axs = plt.subplots(1,2,figsize=(14,6))
##############################
#  time                      #
##############################

plot_data = {(32,): [], (32, 32): [], (32, 32, 32): [], (32, 32, 32, 32): []}
for model in plot_data:
    model_name = "net_{}.pt".format("_".join([str(m) for m in model]))
    #  print(model_name)
    #  input()
    for d in delta:
        idx = dataDict[(model_name, "train_2.jpg", d)]
        plot_data[model].append(data[idx, 2])
#  print(plot_data)
#  input()

i = 0
for key, item in plot_data.items():
    #  print(key)
    #  print(item)
    model_name = "(784, {}, 10)".format(", ".join([str(m) for m in key]))
    axs[0].plot(delta, item, c = "C{}".format(i), label = model_name)
    i = i + 1


axs[0].xaxis.set_tick_params(labelsize=8)
axs[0].yaxis.set_tick_params(labelsize=8)
axs[0].set_xlabel('Delta', fontsize=10)
axs[0].set_ylabel('Time consumed with dual certificate', fontsize=10)
axs[0].set_yscale("log")
axs[0].legend()

axs[0].set_title("(a)", y = -0.15)

##############################
#  step                      #
##############################

plot_data = {(32,): [], (32, 32): [], (32, 32, 32): [], (32, 32, 32, 32): []}
for model in plot_data:
    model_name = "net_{}.pt".format("_".join([str(m) for m in model]))
    #  print(model_name)
    #  input()
    for d in delta:
        idx = dataDict[(model_name, "train_3.jpg", d)]
        plot_data[model].append(data[idx, 3])
#  print(plot_data)
#  input()

i = 0
for key, item in plot_data.items():
    #  print(key)
    #  print(item)
    model_name = "(784, {}, 10)".format(", ".join([str(m) for m in key]))
    axs[1].plot(delta, item, c = "C{}".format(i), label = model_name)
    i = i + 1


axs[1].xaxis.set_tick_params(labelsize=8)
axs[1].yaxis.set_tick_params(labelsize=8)
axs[1].set_xlabel('Delta', fontsize=10)
axs[1].set_ylabel('Iteration with dual certificate', fontsize=10)
axs[1].set_yscale("log")
axs[1].legend()

axs[1].set_title("(b)", y = -0.15)

fig.tight_layout() 
plt.savefig("../Figure_scalibility_sensitivity.png",bbox_inches='tight')
#  plt.show()

