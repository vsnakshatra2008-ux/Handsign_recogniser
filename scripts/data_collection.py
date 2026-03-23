import cv2
import os
import time

gesture = "thumbs_up"

save_path = f"dataset/{gesture}"
os.makedirs(save_path, exist_ok=True)

# FIX: continue numbering
existing_files = os.listdir(save_path)
count = len(existing_files)

cap = cv2.VideoCapture(0)

last_time = time.time()

print("Auto capture every 2 seconds... Press ESC to exit")

while True:
    success, img = cap.read()
    if not success:
        break

    cv2.imshow("Collect Data", img)

    current_time = time.time()

    if current_time - last_time > 2:
        file_name = f"{save_path}/{gesture}_{count}.jpg"
        cv2.imwrite(file_name, img)
        count += 1
        print(f"Saved {file_name}")
        last_time = current_time

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()