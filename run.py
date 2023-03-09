
import os

def getTime():
    with open("log/time.out", "r") as f:
        for s in f:
            s = s.strip()
            if (s.startswith("real")):
                s = s.split(' ')
                #  print(s)
                return s[1]
    assert(False)

def getIteration():
    with open("log/log.out", "r") as f:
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
    with open("log/log.out", "r") as f:
        for s in f:
            s = s.strip()
            #  print(s)
            #  print(s.split())
            if s.startswith("NeuralNetwork is safe") or (len(s.split()) > 3 and s.split()[2] == 'safe'):
                return "Safe"
            elif s.startswith("NeuralNetwork is not safe") or (len(s.split()) > 3 and s.split()[2] == 'unsafe'):
                return "Unsafe"
    return "Unknown"

base_dir = os.path.dirname(os.path.abspath(__file__))

model_list = []
#  model_list.extend(["{}/data/MNIST/model/net_64.pt".format(base_dir)])
#  model_list.extend(["{}/data/MNIST/model/net_256.pt".format(base_dir)])
 
#model_list.extend(["{}/data/MNIST/model/net_64.pt".format(base_dir), "{}/data/MNIST/model/net_128.pt".format(base_dir), \
#    "{}/data/MNIST/model/net_256.pt".format(base_dir) ])
#model_list.extend(["{}/data/MNIST/model/net_64_64.pt".format(base_dir), "{}/data/MNIST/model/net_128_64.pt".format(base_dir) ])
#model_list.extend(["{}/data/MNIST/model/net_32.pt".format(base_dir), "{}/data/MNIST/model/net_32_32.pt".format(base_dir), "{}/data/MNIST/model/net_32_32_32.pt".format(base_dir), "{}/data/MNIST/model/net_32_32_32_32.pt".format(base_dir)])
model_list.append("{}/data/MNIST/model/net_64.pt".format(base_dir))

#  image_list = ["{}/data/MNIST/image/train_2.jpg".format(base_dir)]
image_list = ["{}/data/MNIST/image/train_2.jpg".format(base_dir)] #, "{}/data/MNIST/image/train_2.jpg".format(base_dir), "{}/data/MNIST/image/train_3.jpg".format(base_dir), "{}/data/MNIST/image/train_4.jpg".format(base_dir), "{}/data/MNIST/image/train_5.jpg".format(base_dir)]

#delta_list = [ 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08 ]
delta_list = [ 0.01 ]

command = "python3 src/mnist_verification.py"
#  command = "python3 tool/PeregriNN/peregriNN.py"

with open("run.csv", "a") as f:
    f.write("model name, image, delta, time, iteration\n");
    for image in image_list:
        for model in model_list:
            for delta in delta_list:
                model_name = model.split('/')[-1]
                image_name = image.split('/')[-1]
                print("model: {}, image: {}, delta: {}".format(model_name, image_name, delta))
                #  input()

                os.system("/usr/bin/time -p -o log/time.out {} {} {} {} > log/log.out".format(command, model, image, delta))
                #  print("/usr/bin/time -p -o log/time.out {} {} {} {} > log/log.out".format(command, model, image, delta))
                #  input()

                time = getTime()
                iteration = getIteration()
                result = getResult()

                output_data = [model_name, image_name, delta, time, iteration, result]
                output = ", ".join(["{}"] * len(output_data)) + "\n"

                print(output.format(*output_data))
                f.write(output.format(*output_data))
                #  input()







