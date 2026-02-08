import cv2
import os
import numpy as np
import mediapipe as mp

# MediaPipe setup (TWO HANDS)
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
mp_draw = mp.solutions.drawing_utils

# Gestures to collect
GESTURES = ["I LOVE YOU","HELLO", "YES", "NO", "THANKYOU"]
DATA_PATH = "data"
SEQUENCE_LENGTH = 30
SAMPLES_PER_GESTURE = 30
FEATURES = 126  # 2 hands × 21 landmarks × 3

# Create folders
for gesture in GESTURES:
    os.makedirs(os.path.join(DATA_PATH, gesture), exist_ok=True)

cap = cv2.VideoCapture(0)

for gesture in GESTURES:
    print(f"\nCollecting data for {gesture}")
    input("Press ENTER to start...")

    for sample in range(SAMPLES_PER_GESTURE):
        sequence = []

        for frame_num in range(SEQUENCE_LENGTH):
            ret, frame = cap.read()
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            result = hands.process(rgb)

            landmarks = []

            if result.multi_hand_landmarks:
                # Collect landmarks from BOTH hands
                for hand_landmarks in result.multi_hand_landmarks:
                    for lm in hand_landmarks.landmark:
                        landmarks.extend([lm.x, lm.y, lm.z])

                # Draw both hands
                for hand_landmarks in result.multi_hand_landmarks:
                    mp_draw.draw_landmarks(
                        frame, hand_landmarks, mp_hands.HAND_CONNECTIONS
                    )

            # Pad zeros if only one hand detected
            while len(landmarks) < FEATURES:
                landmarks.extend([0.0, 0.0, 0.0])

            sequence.append(landmarks)

            cv2.putText(
                frame,
                f"{gesture} Sample {sample+1}",
                (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            cv2.imshow("Collecting ISL Data (Two Hands)", frame)
            cv2.waitKey(1)

        # Save one sequence
        np.save(os.path.join(DATA_PATH, gesture, f"{sample}.npy"), sequence)

cap.release()
cv2.destroyAllWindows()
