# SentiScope — AI Sentiment Analysis Dashboard

A real-time sentiment analysis web app with a beautiful dark dashboard, 
Flask backend, SQLite database, and batch analysis support.

---

## Project Structure

```
sentiment_app/
├── app.py            ← Flask backend (API + serve frontend)
├── train_model.py    ← Model training script
├── index.html        ← Frontend dashboard
├── requirements.txt
├── model.pkl         ← Generated after training
├── vectorizer.pkl    ← Generated after training
└── sentiment.db      ← Auto-created on first run
```

---

## Setup (Windows / Mac / Linux)

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the model  *(skip if model.pkl already exists)*
Edit `DATASET_PATH` in `train_model.py` to point to your CSV file, then:
```bash
python train_model.py
```
This creates `model.pkl` and `vectorizer.pkl` next to `app.py`.

### 3. Start the server
```bash
python app.py
```

### 4. Open the dashboard
Visit: **http://127.0.0.1:5000**

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/predict` | Analyze one text |
| POST | `/api/batch` | Analyze up to 50 texts |
| GET  | `/api/stats` | Overall stats + 7-day trend |
| GET  | `/api/history` | Paginated history (filter, search) |
| DELETE | `/api/delete/<id>` | Remove a record |
| GET  | `/api/export` | Download CSV |
| GET  | `/api/health` | Health check |

### POST /api/predict
```json
{ "text": "I love this product!" }
```
Response:
```json
{
  "sentiment": "positive",
  "confidence": 91.3,
  "all_probs": { "positive": 91.3, "negative": 8.7 },
  "word_count": 4
}
```

### POST /api/batch
```json
{ "texts": ["Great!", "Terrible service", "It was okay"] }
```

### GET /api/history
Query params: `page`, `limit`, `sentiment` (positive/negative), `search`

---

## Features
- ✅ Real-time sentiment prediction
- ✅ Batch analysis (up to 50 texts at once)
- ✅ Sentiment distribution pie chart
- ✅ 7-day trend line chart
- ✅ Paginated history with search & filter
- ✅ Delete individual records
- ✅ CSV export
- ✅ Calibrated confidence scores
- ✅ SQLite database (no setup needed)

---

## Model Details
- **Algorithm**: Logistic Regression + Platt calibration
- **Features**: TF-IDF with unigrams & bigrams (10,000 features)
- **Dataset**: Sentiment140 (1.6M tweets)
- **Sample size**: 80,000 (configurable in train_model.py)
- **Expected accuracy**: ~79-83%