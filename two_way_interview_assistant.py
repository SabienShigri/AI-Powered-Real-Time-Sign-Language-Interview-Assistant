import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
import threading
import queue
import time
from collections import deque

# -------------------------------
# 1. CONFIGURATION
# -------------------------------
MODEL_PATH = "sign_language_convnext.keras"   
IMG_SIZE = 224
GESTURE_TO_SENTENCE = {
    'A': "Hello, my name is Sabien.",
    'B': "How are you?",
    'C': "I am ready for the interview.",
    'D': "Can you repeat the question?",
    'E': "Thank you for your time."
}
CLASS_NAMES = list(GESTURE_TO_SENTENCE.keys())
SPEECH_QUEUE = queue.Queue()

# -------------------------------
# 2. Build model from scratch (NO custom layers needed)
# -------------------------------
def build_model(num_classes=5):
    base = tf.keras.applications.ConvNeXtTiny(
        include_top=False,
        weights=None,
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        pooling='avg'
    )
    base.trainable = False
    inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = tf.keras.applications.convnext.preprocess_input(inputs)
    x = base(x, training=False)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    return models.Model(inputs, outputs)

print("Building model architecture...")
model = build_model(num_classes=5)
print("Loading trained weights from", MODEL_PATH)
model.load_weights(MODEL_PATH)   # works for .h5 and .keras
print("✅ Model ready.")

# -------------------------------
# 3. SIGN LANGUAGE PREDICTION
# -------------------------------
def preprocess_frame(frame):
    img = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0   # match training scaling
    return np.expand_dims(img, axis=0)

def predict_gesture(frame):
    processed = preprocess_frame(frame)
    preds = model.predict(processed, verbose=0)
    idx = np.argmax(preds[0])
    confidence = preds[0][idx]
    if confidence < 0.7:
        return None
    return GESTURE_TO_SENTENCE[CLASS_NAMES[idx]]

# -------------------------------
# 4. SPEECH (optional)
# -------------------------------
try:
    import speech_recognition as sr
    SPEECH_AVAILABLE = True
except ImportError:
    SPEECH_AVAILABLE = False
    print("⚠️ speech_recognition not installed – interviewer subtitles disabled")

def speech_recognition_worker():
    if not SPEECH_AVAILABLE:
        return
    recognizer = sr.Recognizer()
    mic = sr.Microphone()
    with mic as source:
        recognizer.adjust_for_ambient_noise(source, duration=1)
        print("🎤 Listening...")
    while True:
        try:
            with mic as source:
                audio = recognizer.listen(source, timeout=None, phrase_time_limit=5)
            text = recognizer.recognize_google(audio, language='en-US')
            if text:
                SPEECH_QUEUE.put(text)
        except:
            pass

# -------------------------------
# 5. MAIN LOOP
# -------------------------------
def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Could not open webcam.")
        return

    if SPEECH_AVAILABLE:
        threading.Thread(target=speech_recognition_worker, daemon=True).start()

    gesture_history = deque(maxlen=10)
    last_stable_sentence = ""
    latest_speech = ""

    print("📸 Interview assistant started. Press 'q' to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        display = frame.copy()

        # Gesture
        sentence = predict_gesture(frame)
        gesture_history.append(sentence if sentence else None)
        sentences = [s for s in gesture_history if s is not None]
        if sentences:
            last_stable_sentence = max(set(sentences), key=sentences.count)

        # Latest speech
        while not SPEECH_QUEUE.empty():
            latest_speech = SPEECH_QUEUE.get()

        # Draw
        cv2.rectangle(display, (20, 20), (frame.shape[1]-20, 80), (0,0,0), -1)
        cv2.putText(display, "Interviewer:", (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
        cv2.putText(display, latest_speech[:80] if latest_speech else "",
                    (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

        cv2.rectangle(display, (20, frame.shape[0]-90),
                      (frame.shape[1]-20, frame.shape[0]-20), (0,0,0), -1)
        cv2.putText(display, "Signer:", (30, frame.shape[0]-60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
        if last_stable_sentence:
            cv2.putText(display, last_stable_sentence[:80],
                        (30, frame.shape[0]-30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)

        cv2.imshow('Two-Way Interview Assistant', display)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()