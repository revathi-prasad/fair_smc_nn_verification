from PIL import Image
import numpy as np

data = np.array([[0]], dtype = float)
#  data = np.array([[255,0]], dtype = float)
#  data = np.ones((1,1))
image = Image.fromarray(data)
image = image.convert("P")
#  print(np.array(image))
image.save("image/image_shine.png")
#  image.save("image/image_trivial.jpg")
