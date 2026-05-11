import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# Load trained model
model = load_model("rose_model.h5")

# Load image
img = image.load_img(
    "test.jpg",
    target_size=(128,128)
)

# Convert image to array
img_array = image.img_to_array(img)

# Expand dimensions
img_array = np.expand_dims(img_array, axis=0)

# Normalize image
img_array = img_array / 255.0

# Predict
prediction = model.predict(img_array)

# Class names
classes = [
    "Healthy_Leaf_Rose",
    "Rose_Rust",
    "Rose_sawfly_Rose_slug"
]

# Get result
result = classes[np.argmax(prediction)]

print("Prediction:", result)