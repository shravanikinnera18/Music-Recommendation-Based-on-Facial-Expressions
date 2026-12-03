import os
import shutil
import time

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Input,
    Conv2D,
    BatchNormalization,
    MaxPooling2D,
    Dropout,
    Flatten,
    Dense,
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import (
    ModelCheckpoint,
    EarlyStopping,
    ReduceLROnPlateau,
)

# ----------------------------------
# 1. Find the dataset automatically
# ----------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")

CANDIDATE_PATHS = [
    (
        os.path.join(BASE_DIR, "model", "train"),
        os.path.join(BASE_DIR, "model", "test"),
    ),
    (
        r"C:\Users\shrav\Downloads\fer 2013\train",
        r"C:\Users\shrav\Downloads\fer 2013\test",
    ),
]

train_dir = val_dir = None

for train_candidate, val_candidate in CANDIDATE_PATHS:
    if os.path.isdir(train_candidate) and os.path.isdir(val_candidate):
        train_dir, val_dir = train_candidate, val_candidate
        break

if train_dir is None:
    raise FileNotFoundError(
        "FER-2013 folders not found. Put 'train' and 'test' folders "
        "inside the 'model' folder, or edit CANDIDATE_PATHS above."
    )

print("Training data:", train_dir)
print("Validation data:", val_dir)

# ----------------------------------
# 2. Data generators
# ----------------------------------

# Augmentation only on training data
train_datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.1,
    brightness_range=(0.8, 1.2),
    horizontal_flip=True,
)

val_datagen = ImageDataGenerator(rescale=1.0 / 255)

train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(48, 48),
    batch_size=64,
    color_mode="rgb",
    class_mode="categorical",
    shuffle=True,
)

val_generator = val_datagen.flow_from_directory(
    val_dir,
    target_size=(48, 48),
    batch_size=64,
    color_mode="rgb",
    class_mode="categorical",
    shuffle=False,
)

# Safety check: class order must match EMOTION_LABELS in backend.py
expected = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
found = [name.lower() for name in train_generator.class_indices]

print("Detected classes:", train_generator.class_indices)

assert found == expected, f"Class order mismatch: {found}"

num_classes = len(expected)

# ----------------------------------
# 3. Class weights (softened)
# ----------------------------------

counts = np.bincount(train_generator.classes)

class_weight = {
    i: float((counts.sum() / (num_classes * c)) ** 0.5)
    for i, c in enumerate(counts)
}

print("Class weights:", class_weight)

# ----------------------------------
# 4. CNN architecture
# ----------------------------------


def conv_block(filters, dropout):
    return [
        Conv2D(filters, (3, 3), padding="same", activation="relu"),
        BatchNormalization(),
        Conv2D(filters, (3, 3), padding="same", activation="relu"),
        BatchNormalization(),
        MaxPooling2D(2, 2),
        Dropout(dropout),
    ]


model = Sequential(
    [Input(shape=(48, 48, 3))]
    + conv_block(32, 0.25)
    + conv_block(64, 0.25)
    + conv_block(128, 0.30)
    + [
        Flatten(),
        Dense(256, activation="relu"),
        BatchNormalization(),
        Dropout(0.5),
        Dense(num_classes, activation="softmax"),
    ]
)

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)

model.summary()

# ----------------------------------
# 5. Training
# ----------------------------------

os.makedirs(MODEL_DIR, exist_ok=True)

best_path = os.path.join(MODEL_DIR, "best_model.keras")

callbacks = [
    ModelCheckpoint(
        best_path,
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1,
    ),
    EarlyStopping(
        monitor="val_accuracy",
        patience=8,
        verbose=1,
    ),
    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        verbose=1,
    ),
]

model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=50,
    class_weight=class_weight,
    callbacks=callbacks,
)

# ----------------------------------
# 6. Save the BEST epoch for backend.py
# ----------------------------------

best_model = tf.keras.models.load_model(best_path)

final_path = os.path.join(MODEL_DIR, "model.h5")

# Keep a backup of the previous model before overwriting it
if os.path.exists(final_path):
    backup_path = os.path.join(
        MODEL_DIR,
        "model_backup_" + time.strftime("%Y%m%d_%H%M%S") + ".h5",
    )
    shutil.copy2(final_path, backup_path)
    print("Old model backed up to:", backup_path)

best_model.save(final_path)

# ----------------------------------
# 7. Report accuracy, overall and per emotion
# ----------------------------------

loss, acc = best_model.evaluate(val_generator, verbose=0)

print(f"\nBest model validation accuracy: {acc * 100:.2f}%")

predictions = np.argmax(best_model.predict(val_generator, verbose=0), axis=1)
true_labels = val_generator.classes

print("\nAccuracy per emotion:")

for index, name in enumerate(expected):
    mask = true_labels == index
    correct = np.mean(predictions[mask] == index) * 100
    print(f"  {name:<9} {correct:5.1f}%  ({mask.sum()} test images)")

print("\nTraining complete!")
print("Model saved to:", final_path)
