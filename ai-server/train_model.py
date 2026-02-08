import numpy as np
import os
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.utils import to_categorical

DATA_PATH = "data"
GESTURES = ["I LOVE YOU", "HELLO", "YES", "NO", "THANKYOU"]

SEQUENCE_LENGTH = 30
FEATURES = 126  # ✅ TWO HANDS

label_map = {label: num for num, label in enumerate(GESTURES)}

X, y = [], []

for gesture in GESTURES:
    folder = os.path.join(DATA_PATH, gesture)
    for file in os.listdir(folder):
        sequence = np.load(os.path.join(folder, file))

        # ✅ STRICT SHAPE CHECK
        if sequence.shape == (SEQUENCE_LENGTH, FEATURES):
            X.append(sequence)
            y.append(label_map[gesture])
        else:
            print(f"Skipped {gesture}/{file} due to shape {sequence.shape}")

X = np.array(X)
y = to_categorical(y)

print("Final dataset shape:")
print("X:", X.shape)
print("y:", y.shape)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = Sequential([
    LSTM(
        64,
        return_sequences=True,
        activation="relu",
        input_shape=(SEQUENCE_LENGTH, FEATURES)
    ),
    LSTM(128, return_sequences=False, activation="relu"),
    Dense(64, activation="relu"),
    Dense(len(GESTURES), activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

model.fit(
    X_train,
    y_train,
    epochs=30,
    validation_data=(X_test, y_test)
)

model.save("isl_model.h5")
print("✅ Two-hand ISL model trained and saved as isl_model.h5")
