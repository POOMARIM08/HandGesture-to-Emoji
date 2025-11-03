import cv2
import mediapipe as mp
import csv
import os

# Setup MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

# Open webcam
cap = cv2.VideoCapture(0)

#gesture ID
gesture_id = int(input("Enter gesture number (e.g. 0 for 👍, 1 for ✌️): "))
data = []

print("Press 's' to save a sample, 'q' to quit")

while True:
    success, img = cap.read()
    img = cv2.flip(img, 1)  # Flip image 
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Collect landmarks
            landmarks = []
            for lm in hand_landmarks.landmark:
                landmarks.append(lm.x)
                landmarks.append(lm.y)

            # If 's' key pressed → save sample
            key = cv2.waitKey(1)
            if key == ord('s'):
                if len(landmarks) == 42:
                    landmarks.append(gesture_id)
                    data.append(landmarks)
                    print(f" Sample saved ({len(data)})")
                else:
                    print(" Incomplete hand detected. Try again.")

            elif key == ord('q'):
                break

    cv2.putText(img, f"Gesture ID: {gesture_id}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
    cv2.imshow("Collecting Gesture Data", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# 📝 Save data to CSV
if data:
    file_exists = os.path.isfile("gesture_data.csv")
    mode = "a" if file_exists else "w"

    with open("gesture_data.csv", mode, newline="") as f:
        writer = csv.writer(f)
        writer.writerows(data)

    print(f"\n Total samples saved: {len(data)}")
else:
    print("\n️ No data collected. Try again.")
