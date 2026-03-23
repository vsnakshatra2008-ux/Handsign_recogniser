import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # hide tensorflow logs

import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load model
model = load_model("hand_model.h5")

# Classes
classes = ['close', 'open', 'thumbs_up']

# Emojis
emoji_map = {
    "open": "✋",
    "close": "✊",
    "peace": "✌️",
    "thumbs_up": "👍"
}

# Image path (CHANGE THIS if needed)
img_path = "test_images/test1.jpg"

# Read image
img = cv2.imread(img_path)

if img is None:
    print("❌ Image not found. Check path!")
    exit()

# Preprocess
img = cv2.resize(img, (64, 64))
img = img / 255.0
img = np.reshape(img, (1, 64, 64, 3))

# Predict
prediction = model.predict(img, verbose=0)

class_index = np.argmax(prediction)
confidence = np.max(prediction)

gesture = classes[class_index]
emoji = emoji_map.get(gesture, "")

# Output
print(f"\n📸 {img_path}")
print(f"👉 {emoji} {gesture.upper()} ({confidence*100:.2f}%)")