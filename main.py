
import os
import gzip
import struct

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp

MODEL_PATH = "models/emnist_letters_52.keras"
CHECKPOINT_PATH = "models/emnist_letters_52_best.keras"

CLASSES = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"

IMG_SIZE = 28
CANVAS_SIZE = 280
BATCH_SIZE = 128
EPOCHS = 6
CONFIDENCE_THRESHOLD = 0.45
MARGIN_THRESHOLD = 0.10
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
DRAW_THICKNESS = 18

os.makedirs("models", exist_ok=True)

try:
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(2)
except RuntimeError:
    pass


def load_emnist_images(path):
    with gzip.open(path, "rb") as file:
        magic, count, rows, cols = struct.unpack(">IIII", file.read(16))
        data = np.frombuffer(file.read(), dtype=np.uint8)

    if magic != 2051 or data.size != count * rows * cols:
        raise ValueError(f"Invalid EMNIST image file: {path}")

    return data.reshape(count, rows, cols)


def load_emnist_labels(path):
    with gzip.open(path, "rb") as file:
        magic, count = struct.unpack(">II", file.read(8))
        labels = np.frombuffer(file.read(), dtype=np.uint8)

    if magic != 2049 or labels.size != count:
        raise ValueError(f"Invalid EMNIST label file: {path}")

    return labels


def correct_emnist_orientation(images):
    images = np.transpose(images, (0, 2, 1))
    return np.flip(images, axis=2).copy()


def prepare_emnist(images, labels):
    mask = (labels >= 10) & (labels <= 61)
    images = correct_emnist_orientation(images[mask])
    labels = (labels[mask] - 10).astype(np.int64)

    return images[..., np.newaxis], labels


def build_model():
    inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 1))

    x = tf.keras.layers.RandomRotation(
        0.035,
        fill_mode="constant",
        fill_value=0.0
    )(inputs)

    x = tf.keras.layers.RandomTranslation(
        0.05,
        0.05,
        fill_mode="constant",
        fill_value=0.0
    )(x)

    x = tf.keras.layers.RandomZoom(
        0.06,
        0.06,
        fill_mode="constant",
        fill_value=0.0
    )(x)

    x = tf.keras.layers.Rescaling(1.0 / 255.0)(x)

    x = tf.keras.layers.Conv2D(
        32, 3, padding="same", use_bias=False
    )(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation("relu")(x)
    x = tf.keras.layers.MaxPooling2D()(x)

    x = tf.keras.layers.Conv2D(
        64, 3, padding="same", use_bias=False
    )(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation("relu")(x)
    x = tf.keras.layers.MaxPooling2D()(x)

    x = tf.keras.layers.Conv2D(
        128, 3, padding="same", use_bias=False
    )(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation("relu")(x)

    x = tf.keras.layers.Flatten()(x)
    x = tf.keras.layers.Dense(256, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.40)(x)

    outputs = tf.keras.layers.Dense(
        len(CLASSES),
        activation="softmax"
    )(x)

    model = tf.keras.Model(inputs, outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


def train_model():
    print("Loading EMNIST dataset...")

    x_train_raw = load_emnist_images("data/train-images.gz")
    y_train_raw = load_emnist_labels("data/train-labels.gz")
    x_test_raw = load_emnist_images("data/test-images.gz")
    y_test_raw = load_emnist_labels("data/test-labels.gz")

    x_train, y_train = prepare_emnist(x_train_raw, y_train_raw)
    x_test, y_test = prepare_emnist(x_test_raw, y_test_raw)

    del x_train_raw, y_train_raw, x_test_raw, y_test_raw

    rng = np.random.default_rng(42)
    indices = rng.permutation(len(x_train))

    val_count = max(1, int(len(indices) * 0.10))

    val_indices = indices[:val_count]
    fit_indices = indices[val_count:]

    x_val, y_val = x_train[val_indices], y_train[val_indices]
    x_fit, y_fit = x_train[fit_indices], y_train[fit_indices]

    del x_train, y_train, indices, val_indices, fit_indices

    train_ds = (
        tf.data.Dataset.from_tensor_slices((x_fit, y_fit))
        .shuffle(min(len(y_fit), 10000))
        .batch(BATCH_SIZE)
        .prefetch(1)
    )

    val_ds = (
        tf.data.Dataset.from_tensor_slices((x_val, y_val))
        .batch(BATCH_SIZE)
        .prefetch(1)
    )

    test_ds = (
        tf.data.Dataset.from_tensor_slices((x_test, y_test))
        .batch(BATCH_SIZE)
        .prefetch(1)
    )

    del x_fit, y_fit, x_val, y_val, x_test, y_test

    model = build_model()

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            CHECKPOINT_PATH,
            monitor="val_accuracy",
            save_best_only=True,
            mode="max",
            verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=2,
            mode="max",
            restore_best_weights=True,
            verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=0.00005,
            verbose=1
        )
    ]

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks
    )

    test_loss, test_accuracy = model.evaluate(test_ds)

    print(f"Test accuracy: {test_accuracy * 100:.2f}%")
    print(f"Test loss: {test_loss:.4f}")

    model.save(MODEL_PATH)

    return model


if os.path.exists(MODEL_PATH):
    print("Loading saved alphabet model...")
    model = tf.keras.models.load_model(MODEL_PATH)
else:
    model = train_model()


mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    model_complexity=0,
    min_detection_confidence=0.65,
    min_tracking_confidence=0.60
)

cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)

if not cap.isOpened():
    hands.close()
    raise RuntimeError("Could not open webcam. Check camera access.")

canvas = np.zeros((CANVAS_SIZE, CANVAS_SIZE), dtype=np.uint8)

previous_x, previous_y = None, None
prediction_text = "Draw a letter"
confidence_text = ""


def prepare_canvas(drawing_canvas):
    coords = cv2.findNonZero(drawing_canvas)

    if coords is None:
        return None

    x, y, width, height = cv2.boundingRect(coords)
    letter = drawing_canvas[y:y + height, x:x + width]

    target_size = 20
    scale = target_size / max(width, height)

    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))

    interpolation = (
        cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    )

    resized = cv2.resize(
        letter,
        (new_width, new_height),
        interpolation=interpolation
    )

    image = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)

    start_x = (IMG_SIZE - new_width) // 2
    start_y = (IMG_SIZE - new_height) // 2

    image[
        start_y:start_y + new_height,
        start_x:start_x + new_width
    ] = resized

    image = cv2.dilate(
        image,
        np.ones((2, 2), dtype=np.uint8),
        iterations=1
    )

    moments = cv2.moments(image)

    if moments["m00"] > 0:
        center_x = moments["m10"] / moments["m00"]
        center_y = moments["m01"] / moments["m00"]

        shift_x = int(round((IMG_SIZE / 2) - center_x))
        shift_y = int(round((IMG_SIZE / 2) - center_y))

        transform = np.float32([
            [1, 0, shift_x],
            [0, 1, shift_y]
        ])

        image = cv2.warpAffine(
            image,
            transform,
            (IMG_SIZE, IMG_SIZE),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0
        )

    image = np.transpose(image, (1, 0))
    image = np.flip(image, axis=1).copy()

    return image.astype(np.float32).reshape(
        1, IMG_SIZE, IMG_SIZE, 1
    )


def predict_letter(drawing_canvas):
    processed = prepare_canvas(drawing_canvas)

    if processed is None:
        return None

    probabilities = model(processed, training=False).numpy()[0]

    best_two = np.argpartition(probabilities, -2)[-2:]
    best_two = best_two[
        np.argsort(probabilities[best_two])[::-1]
    ]

    best_index = int(best_two[0])
    second_index = int(best_two[1])

    confidence = float(probabilities[best_index])
    margin = confidence - float(probabilities[second_index])

    return CLASSES[best_index], confidence, margin


try:
    print("AirDraw Alphabet Recognition started!")
    print("P = Predict | C = Clear | Q = Quit")

    while True:
        success, frame = cap.read()

        if not success:
            print("Unable to read webcam frame.")
            break

        frame = cv2.flip(frame, 1)

        frame_height, frame_width = frame.shape[:2]

        crop_size = min(frame_width, frame_height)

        crop_left = (frame_width - crop_size) // 2
        crop_top = (frame_height - crop_size) // 2

        crop_right = crop_left + crop_size
        crop_bottom = crop_top + crop_size

        cv2.rectangle(
            frame,
            (crop_left, crop_top),
            (crop_right, crop_bottom),
            (255, 180, 0),
            2
        )

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]

            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            landmarks = hand_landmarks.landmark

            index_up = landmarks[8].y < landmarks[6].y
            middle_down = landmarks[12].y > landmarks[10].y
            ring_down = landmarks[16].y > landmarks[14].y
            pinky_down = landmarks[20].y > landmarks[18].y

            drawing = (
                index_up and middle_down and ring_down and pinky_down
            )

            if drawing:
                x = int(landmarks[8].x * frame_width)
                y = int(landmarks[8].y * frame_height)

                inside_square = (
                    crop_left <= x < crop_right
                    and crop_top <= y < crop_bottom
                )

                if inside_square:
                    canvas_x = int(
                        (x - crop_left) * CANVAS_SIZE / crop_size
                    )
                    canvas_y = int(
                        (y - crop_top) * CANVAS_SIZE / crop_size
                    )

                    canvas_x = int(
                        np.clip(canvas_x, 0, CANVAS_SIZE - 1)
                    )
                    canvas_y = int(
                        np.clip(canvas_y, 0, CANVAS_SIZE - 1)
                    )

                    if previous_x is not None:
                        cv2.line(
                            canvas,
                            (previous_x, previous_y),
                            (canvas_x, canvas_y),
                            255,
                            DRAW_THICKNESS,
                            lineType=cv2.LINE_AA
                        )

                    previous_x, previous_y = canvas_x, canvas_y

                else:
                    previous_x, previous_y = None, None

            else:
                previous_x, previous_y = None, None

        else:
            previous_x, previous_y = None, None

        cv2.putText(
            frame,
            prediction_text,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            confidence_text,
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2
        )

        cv2.imshow("AirDraw - Webcam", frame)
        cv2.imshow("Air Drawing Canvas", canvas)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("p"):
            result = predict_letter(canvas)

            if result is None:
                prediction_text = "Draw a letter first"
                confidence_text = ""

            else:
                letter, confidence, margin = result

                if (
                    confidence < CONFIDENCE_THRESHOLD
                    or margin < MARGIN_THRESHOLD
                ):
                    prediction_text = "Uncertain - draw again"
                    confidence_text = (
                        f"Best match: {letter} | "
                        f"Confidence: {confidence * 100:.1f}%"
                    )

                else:
                    prediction_text = f"Prediction: {letter}"
                    confidence_text = (
                        f"Confidence: {confidence * 100:.1f}%"
                    )

                print(
                    f"Predicted: {letter} | "
                    f"Confidence: {confidence * 100:.2f}% | "
                    f"Top-two margin: {margin * 100:.2f}%"
                )

        elif key == ord("c"):
            canvas[:] = 0
            prediction_text = "Draw a letter"
            confidence_text = ""
            previous_x, previous_y = None, None

        elif key == ord("q"):
            break

finally:
    cap.release()
    hands.close()
    cv2.destroyAllWindows()
    print("AirDraw closed.")
