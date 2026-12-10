import base64
import cv2
import mediapipe as mp
import numpy as np
import torch
import torch.nn as nn
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)

# أسماء الإشارات بنفس ترتيب التدريب
CLASS_NAMES = ["hello", "yes", "peace"]

# نفس بنية المودال
class SignModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(42, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 3)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x

# تحميل المودال المحفوظ مرة واحدة
model = SignModel()
model.load_state_dict(torch.load("sign_model.pth", map_location="cpu"))
model.eval()

# تجهيز MediaPipe لليد
mp_hands = mp.solutions.hands
hand_model = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    model_complexity=0,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/translate")
def translate():
    return render_template("translate.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    image_data = data.get("image")

    if not image_data:
        return jsonify({"detected": False, "label": None})

    # تحويل الصورة من base64 إلى صورة يفهمها OpenCV
    encoded = image_data.split(",", 1)[1] if "," in image_data else image_data
    img_bytes = base64.b64decode(encoded)
    np_arr = np.frombuffer(img_bytes, np.uint8)
    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    if frame is None:
        return jsonify({"detected": False, "label": None})

    # قلب الصورة مثل المرآة وتحويلها إلى RGB لـ MediaPipe
    frame = cv2.flip(frame, 1)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hand_model.process(frame_rgb)

    # إذا لم يجد يداً في الصورة
    if not result.multi_hand_landmarks:
        return jsonify({"detected": False, "label": None})

    # استخراج 42 إحداثية نسبية للمعصم (نفس طريقتك)
    hand_landmarks = result.multi_hand_landmarks[0]
    wrist = hand_landmarks.landmark[0]

    features = []
    for lm in hand_landmarks.landmark:
        features.append(lm.x - wrist.x)
        features.append(lm.y - wrist.y)

    # تمرير القيم للمودال
    x_input = torch.FloatTensor(features).unsqueeze(0)
    with torch.no_grad():
        output = model(x_input)
        class_index = int(torch.argmax(output, dim=1).item())

    return jsonify({
        "detected": True,
        "label": CLASS_NAMES[class_index]
    })

if __name__ == "__main__":
    app.run(debug=True)