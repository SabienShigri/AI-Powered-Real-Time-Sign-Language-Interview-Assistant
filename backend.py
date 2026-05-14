import base64
import cv2
import numpy as np
import tensorflow as tf
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
import uvicorn

app = FastAPI()

MODEL_PATH = "sign_language_convnext.keras"
IMG_SIZE = 224
NUM_CLASSES = 5

GESTURE_TO_SENTENCE = {
    'A': "Hello, my name is Sabien.",
    'B': "How are you?",
    'C': "I am ready for the interview.",
    'D': "Can you repeat the question?",
    'E': "Thank you for your time."
}
CLASS_NAMES = list(GESTURE_TO_SENTENCE.keys())

# Build model and load weights (no custom layers)
def build_model():
    base = tf.keras.applications.ConvNeXtTiny(
        include_top=False, weights=None,
        input_shape=(IMG_SIZE, IMG_SIZE, 3), pooling='avg')
    inputs = tf.keras.Input((IMG_SIZE, IMG_SIZE, 3))
    x = tf.keras.applications.convnext.preprocess_input(inputs)
    x = base(x, training=False)
    x = tf.keras.layers.Dropout(0.5)(x)
    outputs = tf.keras.layers.Dense(NUM_CLASSES, activation='softmax')(x)
    return tf.keras.Model(inputs, outputs)

print("Building model...")
model = build_model()
model.load_weights(MODEL_PATH)
print("✅ Model ready.")

def preprocess_frame(frame_bytes):
    img = np.frombuffer(base64.b64decode(frame_bytes), dtype=np.uint8)
    img = cv2.imdecode(img, cv2.IMREAD_COLOR)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32)   # 0‑255
    return np.expand_dims(img, 0)

def predict_sentence(frame_bytes):
    img = preprocess_frame(frame_bytes)
    preds = model.predict(img, verbose=0)
    idx = np.argmax(preds[0])
    conf = preds[0][idx]
    if conf < 0.1:      # lowered threshold for easier detection
        return None
    return GESTURE_TO_SENTENCE[CLASS_NAMES[idx]]

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            data = await websocket.receive_text()
            sentence = predict_sentence(data)
            if sentence:
                await websocket.send_text(sentence)
            else:
                await websocket.send_text("")   # keep alive
    except WebSocketDisconnect:
        print("Client disconnected")

@app.get("/")
async def get():
    with open("template/index.html") as f:
        return HTMLResponse(f.read())

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)