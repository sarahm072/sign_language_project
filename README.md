#  AI Sign Language Translator

A real-time sign language recognition web application built with **Python**, **PyTorch**, **MediaPipe**, **Flask**, **HTML**, and **CSS**. This prototype captures live webcam video, extracts hand landmarks, classifies hand gestures in real time, and converts the detected signs into both text and speech.

> **Note:** This project was built as a hands-on learning prototype to implement an end-to-end computer vision and web deployment pipeline, currently trained to recognize **3 core gestures**: `HELLO`, `YES`, and `PEACE`.

---

## ✨ Features
- **Real-Time Hand Tracking:** Uses **MediaPipe** to detect hand landmarks from a live webcam feed.
- **Custom Deep Learning Classifier:** Trained a PyTorch model (`sign_model.pth`) to classify extracted hand keypoints into sign labels.
- **Text-to-Speech (TTS):** Includes a **"Speak Text"** feature to read the detected sign aloud.
- **Modern Web Interface:** Clean, responsive UI built with **Flask**, **HTML5**, and **CSS3** featuring a landing page and a live translation dashboard.

---

## 🖐️ Supported Gestures (Prototype Scope)
The current model recognizes three static hand signs:
1. **HELLO** (Open palm)
2. **YES** (Closed fist)
3. **PEACE** (V-sign)

---

## 🛠️ Tech Stack
- **Machine Learning & Computer Vision:** Python, PyTorch, MediaPipe, OpenCV, NumPy
- **Backend:** Flask
- **Frontend:** HTML5, CSS3, JavaScript (Web Speech API / Camera feed)

---

## 📂 Project Structure
```text
├── static/                 # CSS stylesheets and frontend assets
├── templates/              # HTML templates (Landing page & Translation page)
├── app.py                  # Flask web server & real-time inference routes
├── model.py                # Neural network architecture definition
├── train_and_save.py       # Training script that generates sign_model.pth
├── sign_model.pth          # Pre-trained PyTorch model weights
├── sign_recognition_project.py  # Standalone/script testing for sign detection
└── requirements.txt        # Project dependencies
