import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model
import pyttsx3
import time

# ================= LOAD MODEL =================
model = load_model("isl_model.h5")

GESTURES = ["I LOVE YOU","HELLO", "YES", "NO", "THANKYOU"]
SEQUENCE_LENGTH = 30
FEATURES = 126   # ✅ TWO HANDS

sequence = []
last_time = 0     # only time-based control

# ================= TEXT TO SPEECH =================
engine = pyttsx3.init()
engine.setProperty("rate", 150)

# ================= MEDIAPIPE =================
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=2,                 # ✅ TWO HANDS
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

# ================= MAIN LOOP =================
while True:
    ret, frame = cap.read()
    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        landmarks = []

        # Collect BOTH hands landmarks
        for hand_landmarks in result.multi_hand_landmarks:
            for lm in hand_landmarks.landmark:
                landmarks.extend([lm.x, lm.y, lm.z])

        # Draw both hands
        for hand_landmarks in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(
                frame, hand_landmarks, mp_hands.HAND_CONNECTIONS
            )

        # Pad zeros if only one hand is detected
        while len(landmarks) < FEATURES:
            landmarks.extend([0.0, 0.0, 0.0])

        if len(landmarks) == FEATURES:
            sequence.append(landmarks)
            sequence = sequence[-SEQUENCE_LENGTH:]

        if len(sequence) == SEQUENCE_LENGTH:
            prediction = model.predict(
                np.expand_dims(sequence, axis=0),
                verbose=0
            )[0]

            gesture = GESTURES[np.argmax(prediction)]
            confidence = np.max(prediction)

            cv2.putText(
                frame,
                f"{gesture} ({confidence:.2f})",
                (30, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                2,
                (0, 255, 0),
                3
            )

            # 🔊 AUDIO FIX (TIME-BASED ONLY)
            if confidence > 0.8 and time.time() - last_time > 2:
                engine.say(gesture)
                engine.runAndWait()
                last_time = time.time()

    cv2.imshow("ISL Translator (Two Hand + Audio Fixed)", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
