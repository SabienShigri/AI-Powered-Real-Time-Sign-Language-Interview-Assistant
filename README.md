# AI-Powered Real-Time Sign Language Interview Assistant

A two‑way communication system for deaf/mute individuals during interviews.

- **Candidate** uses sign language → translated into text for the interviewer.
- **Interviewer** speaks → transcribed into text for the candidate.

The system uses a fine‑tuned **ConvNeXt‑Tiny** model trained on ASL letters A‑E (99.8% validation accuracy). The web interface mimics a professional video call.

## Features
- Real‑time sign language recognition (5 gestures → full sentences)
- Browser‑based speech recognition (no extra dependencies)
- Smooth temporal smoothing and hand cropping for stable predictions
- Professional video‑call layout

## Tech Stack
- **Backend**: FastAPI, TensorFlow, OpenCV
- **Frontend**: HTML5, JavaScript (WebSocket, WebRTC, Web Speech API)
- **Model**: ConvNeXt‑Tiny fine‑tuned on ASL Alphabet dataset

## Setup

### 1. Clone the repository
```bash
git clone https://github.com/SabienShigri/AI-Powered-Real-Time-Sign-Language-Interview-Assistant.git
cd AI-Powered-Real-Time-Sign-Language-Interview-Assistant


## Download the trained model

The model file is too large for GitHub. Download it from:  
[**sign_language_convnext.keras**](https://drive.google.com/file/d/1fj4kf7GTR4yyYptrHzgljLpo4OxAzJ3a/view?usp=sharing)

Place it in the project root folder before running the app.