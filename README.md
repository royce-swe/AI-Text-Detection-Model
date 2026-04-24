# 🔍 AI Text Detection Engine

A simple Flask web app that uses a machine learning model (TF-IDF + LinearSVC) to detect if text is human-written or AI-generated.

Model is trained with https://www.kaggle.com/datasets/shanegerami/ai-vs-human-text/data

## 🚀 Quick Start

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Train & Save Model** (Requires `AI_Human.csv`):
   ```bash
   python save_model.py
   ```

3. **Run Web App**:
   ```bash
   python app.py
   ```
   Open **http://127.0.0.1:5000** in your browser.

## 🧠 Model Info
- **Accuracy**: 99.92%
- **Pipeline**: TF-IDF (Bigrams) + LinearSVC
- **Serialized Size**: ~2.4 MB

## 📡 API
`POST /api/predict`
```json
{ "text": "Your text here..." }
```
Returns:
```json
{ "prediction": "AI", "confidence": 0.96 }
```

## 📁 Files
- `app.py`: Flask server & API
- `save_model.py`: Training script
- `static/index.html`: Frontend UI
- `ai_detector_model.pkl`: Saved model
