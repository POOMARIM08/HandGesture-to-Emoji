import cv2
import mediapipe as mp
import numpy as np
import pickle
import os

import warnings

#  Suppress protobuf warning
warnings.filterwarnings("ignore", category=UserWarning, module='google.protobuf')


# Load trained model
with open("gesture_model.pkl", "rb") as f:
    model = pickle.load(f)

gesture_names = {
    0: "Good/Ok/Done",
    1: "Not ok",
    2: "Stop/Hifi/Enough",
    3: "close",
    4: "Peace",
    5: "Super/Ok",
    6: "Little heart",
    7: "Hear",
    8: "Forever",
    9: "Punch",
    10: "Rock",
    11: "Call me",
    12: "Please/cute",
    13: "Little",
    14: "Come",
    15: "Palm down",
    16: "One/Up",
    17: "Down",
    18: "Right/Left",
    19: "You"
}

# Setup MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

# Start webcam
cap = cv2.VideoCapture(0)

while True:
    success, img = cap.read()
    img = cv2.flip(img, 1)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            landmarks = []
            for lm in hand_landmarks.landmark:
                landmarks.append(lm.x)
                landmarks.append(lm.y)

            if len(landmarks) == 42:
                probs = model.predict_proba([landmarks])[0]
                confidence = max(probs)
                prediction = np.argmax(probs)

                if confidence > 0.6:  # Only predict if confidence is good
                    gesture_name = gesture_names[prediction]
                    emoji_path = f"emoji_images/{prediction}.png"

                    # Show image
                    if os.path.exists(emoji_path):
                        emoji_img = cv2.imread(emoji_path)
                        emoji_img = cv2.resize(emoji_img, (100, 100))
                        img[10:110, 10:110] = emoji_img

                    # Show label text
                    cv2.putText(img, gesture_name, (10, 130), cv2.FONT_HERSHEY_SIMPLEX,
                                0.9, (255, 255, 255), 2, cv2.LINE_AA)

            mp_draw.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    cv2.imshow("Gesture to Emoji (Image + Name)", img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
