import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # hide tensorflow logs

import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load model
model = load_model("hand_model.h5")

# Classes
classes = ['close', 'open', 'peace', 'thumbs_up']

# Emojis
emoji_map = {
    "open": "✋",
    "close": "✊",
    "peace": "✌️",
    "thumbs_up": "👍"
}

# Start webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Cannot access camera")
    exit()

print("🎥 Press 'q' to quit")

while True:
    ret, frame = cap.read()

    if not ret:
        print("❌ Failed to grab frame")
        break

    # Flip for mirror effect (natural)
    frame = cv2.flip(frame, 1)

    # Define region of interest (center box)
    h, w, _ = frame.shape
    x1, y1 = int(w*0.3), int(h*0.3)
    x2, y2 = int(w*0.7), int(h*0.7)

    roi = frame[y1:y2, x1:x2]

    # Preprocess ROI
    img = cv2.resize(roi, (64, 64))
    img = img / 255.0
    img = np.reshape(img, (1, 64, 64, 3))

    # Predict
    prediction = model.predict(img, verbose=0)

    class_index = np.argmax(prediction)
    confidence = np.max(prediction)

    gesture = classes[class_index]
    emoji = emoji_map.get(gesture, "")

    # Display text
    text = f"{emoji} {gesture.upper()} ({confidence*100:.1f}%)"

    # Draw box
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)

    # Put text
    cv2.putText(frame, text, (x1, y1-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

    # Show frame
    cv2.imshow("Hand Sign Detector", frame)

    # Exit on 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()