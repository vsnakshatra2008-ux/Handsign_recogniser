import os
import numpy as np
import cv2
import tensorflow as tf
from sklearn.model_selection import train_test_split

# ---------------------------
# Dataset path
# ---------------------------
DATASET_PATH = "dataset"

IMG_SIZE = 64

data = []
labels = []

# ---------------------------
# Load dataset
# ---------------------------
classes = os.listdir(DATASET_PATH)

print("Classes found:", classes)

for idx, label in enumerate(classes):
    folder_path = os.path.join(DATASET_PATH, label)

    for img_name in os.listdir(folder_path):
        img_path = os.path.join(folder_path, img_name)

        img = cv2.imread(img_path)
        if img is None:
            continue

        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        data.append(img)
        labels.append(idx)

# ---------------------------
# Convert to numpy
# ---------------------------
data = np.array(data) / 255.0
labels = np.array(labels)

# ---------------------------
# Train-test split
# ---------------------------
X_train, X_test, y_train, y_test = train_test_split(
    data, labels, test_size=0.2, random_state=42
)

# ---------------------------
# Model
# ---------------------------
model = tf.keras.Sequential([
    tf.keras.layers.Conv2D(32, (3,3), activation='relu', input_shape=(64,64,3)),
    tf.keras.layers.MaxPooling2D(2,2),

    tf.keras.layers.Conv2D(64, (3,3), activation='relu'),
    tf.keras.layers.MaxPooling2D(2,2),

    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(len(classes), activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# ---------------------------
# Train
# ---------------------------
model.fit(X_train, y_train, epochs=10, validation_data=(X_test, y_test))

# ---------------------------
# Save model
# ---------------------------
model.save("hand_model.h5")

print("Training complete ✔")