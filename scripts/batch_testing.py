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

# Folder path
folder_path = "test_images"

# Loop through images
for img_name in os.listdir(folder_path):
    img_path = os.path.join(folder_path, img_name)

    img = cv2.imread(img_path)

    if img is None:
        print(f"❌ Skipping {img_name}")
        continue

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
    print(f"\n📸 {img_name}")
    print(f"👉 {emoji} {gesture.upper()} ({confidence*100:.2f}%)")