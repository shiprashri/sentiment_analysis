"""
SentiScope — AI Sentiment Dashboard v2
New features:
  - Emotion detection (rule-based lexicon: joy, anger, fear, surprise, sadness, disgust)
  - Word frequency for word cloud
  - URL/webpage text extraction
  - Notes & tags on predictions
  - Hourly trend + confidence distribution stats
  - Negative spike alert system
"""

from flask import Flask, request, jsonify, send_from_directory, Response
from flask_cors import CORS
import pickle, os, re, sqlite3, json
from datetime import datetime, timedelta
from collections import Counter
from urllib.request import urlopen, Request
from urllib.error import URLError
import html as html_module

app = Flask(__name__)
CORS(app)

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")
VEC_PATH   = os.path.join(BASE_DIR, "vectorizer.pkl")
DB_PATH    = os.path.join(BASE_DIR, "sentiment.db")

model      = None
vectorizer = None

STOP_WORDS = set("""
i me my myself we our ours ourselves you your yours yourself yourselves
he him his himself she her hers herself it its itself they them their
theirs themselves what which who whom this that these those am is are
was were be been being have has had having do does did doing a an the
and but if or because as until while of at by for with about against
between into through during before after above below to from up down
in out on off over under again further then once here there when where
why how all both each few more most other some such no nor not only own
same so than too very can will just don should now
""".split())

EMOTION_LEXICON = {
    "joy":      ["happy","happiness","joy","joyful","excited","excite","love","loved","wonderful",
                 "amazing","great","fantastic","awesome","brilliant","delightful","glad","pleased",
                 "cheerful","elated","thrilled","enjoy","enjoyed","laugh","laughing","smile","smiling",
                 "celebrate","celebration","fun","funny","good","best","excellent","perfect","yay"],
    "anger":    ["angry","anger","furious","rage","mad","hate","hated","disgusted","outraged",
                 "frustrated","frustration","annoyed","annoy","irritated","irritate","hostile",
                 "aggressive","livid","enraged","infuriated","bitter","resentful","fuming","awful"],
    "fear":     ["fear","scared","afraid","terrified","terror","horror","anxious","anxiety","worry",
                 "worried","nervous","panic","panicked","dread","dreading","frightened","uneasy",
                 "apprehensive","phobia","nightmare","tense","stressed","stress","threat","threatening"],
    "sadness":  ["sad","sadness","unhappy","depressed","depression","grief","grieve","sorrow",
                 "sorrowful","miserable","cry","crying","tears","heartbroken","lonely","alone",
                 "hopeless","hopelessness","disappointed","disappointment","regret","regretful",
                 "gloomy","devastated","upset","mourn","mourning","hurt","painful"],
    "surprise": ["surprised","surprise","shocking","shocked","unexpected","unbelievable","wow",
                 "amazing","astonishing","astonished","stunned","staggering","incredible","omg",
                 "suddenly","sudden","whoa","unreal","remarkable","extraordinary"],
    "disgust":  ["disgusting","disgust","gross","nasty","revolting","repulsive","sick","sickening",
                 "vile","horrible","horrid","yuck","eww","appalling","dreadful","foul","hideous",
                 "repelled","nauseating","nausea","offensive","repugnant"],
}

def detect_emotions(text):
    words = re.sub(r"[^a-z\s]", "", text.lower()).split()
    scores = {}
    for emotion, keywords in EMOTION_LEXICON.items():
        kw_set = set(keywords)
        scores[emotion] = sum(1 for w in words if w in kw_set)
    total = sum(scores.values()) or 1
    return {e: round(c / total * 100, 1) for e, c in scores.items()}

def preprocess(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+|#\w+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    words = [w for w in text.split() if w not in STOP_WORDS and len(w) > 2]
    return " ".join(words)

def extract_keywords(text, top_n=30):
    words = re.sub(r"[^a-z\s]", "", text.lower()).split()
    filtered = [w for w in words if w not in STOP_WORDS and len(w) > 2]
    counts = Counter(filtered).most_common(top_n)
    return [{"word": w, "count": c} for w, c in counts]

def fetch_url_text(url):
    if not url.startswith(("http://", "https://")):
        url = "https://" + url
    req = Request(url, headers={"User-Agent": "Mozilla/5.0 SentiScope/2.0"})
    try:
        with urlopen(req, timeout=8) as resp:
            raw = resp.read().decode("utf-8", errors="ignore")
    except URLError as e:
        raise ValueError(f"Could not fetch URL: {e}")
    raw = re.sub(r"<script[^>]*>.*?</script>", " ", raw, flags=re.DOTALL|re.IGNORECASE)
    raw = re.sub(r"<style[^>]*>.*?</style>",   " ", raw, flags=re.DOTALL|re.IGNORECASE)
    raw = re.sub(r"<[^>]+>", " ", raw)
    raw = html_module.unescape(raw)
    raw = re.sub(r"\s+", " ", raw).strip()
    return raw[:3000]

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db()
    c = conn.cursor()
    c.executescript("""
        CREATE TABLE IF NOT EXISTS predictions (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            text       TEXT NOT NULL,
            processed  TEXT,
            sentiment  TEXT NOT NULL,
            confidence REAL NOT NULL,
            emotions   TEXT,
            source     TEXT DEFAULT 'manual',
            note       TEXT DEFAULT '',
            tags       TEXT DEFAULT '',
            created_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_sentiment ON predictions(sentiment);
        CREATE INDEX IF NOT EXISTS idx_created   ON predictions(created_at);
        CREATE TABLE IF NOT EXISTS alerts (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            message    TEXT NOT NULL,
            level      TEXT DEFAULT 'warning',
            seen       INTEGER DEFAULT 0,
            created_at TEXT NOT NULL
        );
    """)
    existing = {row[1] for row in c.execute("PRAGMA table_info(predictions)")}
    for col, typedef in [("emotions","TEXT"),("note","TEXT DEFAULT ''"),("tags","TEXT DEFAULT ''")]:
        if col not in existing:
            c.execute(f"ALTER TABLE predictions ADD COLUMN {col} {typedef}")
    conn.commit()
    conn.close()

def save_prediction(text, processed, sentiment, confidence, emotions=None, source="manual"):
    conn = get_db()
    conn.execute(
        "INSERT INTO predictions (text,processed,sentiment,confidence,emotions,source,note,tags,created_at) VALUES (?,?,?,?,?,?,?,?,?)",
        (text, processed, sentiment, round(confidence,6), json.dumps(emotions or {}), source, "", "", datetime.now().isoformat())
    )
    conn.commit()
    conn.close()
    check_negative_spike()

def check_negative_spike(window_minutes=10, threshold=5):
    conn = get_db()
    c = conn.cursor()
    since = (datetime.now() - timedelta(minutes=window_minutes)).isoformat()
    c.execute("SELECT COUNT(*) as cnt FROM predictions WHERE sentiment='negative' AND created_at >= ?", (since,))
    count = c.fetchone()["cnt"]
    if count >= threshold:
        since5 = (datetime.now() - timedelta(minutes=5)).isoformat()
        c.execute("SELECT id FROM alerts WHERE seen=0 AND created_at >= ?", (since5,))
        if not c.fetchone():
            msg = f"Spike detected: {count} negative predictions in the last {window_minutes} minutes!"
            conn.execute("INSERT INTO alerts (message,level,seen,created_at) VALUES (?,?,0,?)",
                         (msg, "danger", datetime.now().isoformat()))
            conn.commit()
    conn.close()

def load_model():
    global model, vectorizer
    with open(MODEL_PATH, "rb") as f: model = pickle.load(f)
    with open(VEC_PATH,   "rb") as f: vectorizer = pickle.load(f)
    print("Model loaded")

def run_prediction(text):
    processed  = preprocess(text)
    vec        = vectorizer.transform([processed])
    pred       = model.predict(vec)[0]
    proba      = model.predict_proba(vec)[0]
    confidence = float(max(proba))
    classes    = model.classes_.tolist()
    all_probs  = {cls: round(float(p)*100,1) for cls,p in zip(classes,proba)}
    emotions   = detect_emotions(text)
    return pred, confidence, processed, all_probs, emotions

@app.route("/")
def index():
    return send_from_directory(".", "index.html")

@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text: return jsonify({"error": "No text provided"}), 400
    if len(text) > 5000: return jsonify({"error": "Text too long"}), 400
    pred, conf, processed, all_probs, emotions = run_prediction(text)
    save_prediction(text, processed, pred, conf, emotions)
    return jsonify({"sentiment":pred,"confidence":round(conf*100,1),"all_probs":all_probs,
                    "emotions":emotions,"word_count":len(text.split()),"keywords":extract_keywords(text,20)})

@app.route("/api/batch", methods=["POST"])
def batch_predict():
    data  = request.get_json(silent=True) or {}
    texts = data.get("texts", [])
    if not texts or not isinstance(texts,list): return jsonify({"error":"Provide a texts array"}),400
    if len(texts) > 100: return jsonify({"error":"Max 100 texts"}),400
    results = []
    for text in texts:
        text = str(text).strip()
        if not text: continue
        pred, conf, processed, all_probs, emotions = run_prediction(text)
        save_prediction(text, processed, pred, conf, emotions, source="batch")
        results.append({"text":text[:80],"sentiment":pred,"confidence":round(conf*100,1),"emotions":emotions})
    return jsonify({"results":results,"count":len(results)})

@app.route("/api/analyze-url", methods=["POST"])
def analyze_url():
    data = request.get_json(silent=True) or {}
    url  = (data.get("url") or "").strip()
    if not url: return jsonify({"error":"No URL provided"}),400
    try:
        page_text = fetch_url_text(url)
    except ValueError as e:
        return jsonify({"error":str(e)}),422
    if len(page_text) < 20:
        return jsonify({"error":"Could not extract text from URL"}),422
    pred, conf, processed, all_probs, emotions = run_prediction(page_text)
    save_prediction(page_text, processed, pred, conf, emotions, source="url")
    return jsonify({"url":url,"text":page_text[:500]+("..." if len(page_text)>500 else ""),
                    "sentiment":pred,"confidence":round(conf*100,1),"all_probs":all_probs,
                    "emotions":emotions,"keywords":extract_keywords(page_text,20),"char_count":len(page_text)})

@app.route("/api/note/<int:pred_id>", methods=["PATCH"])
def update_note(pred_id):
    data = request.get_json(silent=True) or {}
    note = (data.get("note") or "")[:500]
    tags = (data.get("tags") or "")[:200]
    conn = get_db()
    conn.execute("UPDATE predictions SET note=?,tags=? WHERE id=?", (note,tags,pred_id))
    conn.commit(); conn.close()
    return jsonify({"updated":pred_id,"note":note,"tags":tags})

@app.route("/api/stats")
def stats():
    conn = get_db(); c = conn.cursor()
    c.execute("SELECT sentiment,COUNT(*) as cnt FROM predictions GROUP BY sentiment")
    counts = {r["sentiment"]:r["cnt"] for r in c.fetchall()}
    c.execute("SELECT COUNT(*) as total FROM predictions")
    total = c.fetchone()["total"]
    today = datetime.now().date().isoformat()
    c.execute("SELECT COUNT(*) as cnt FROM predictions WHERE created_at >= ?", (today,))
    today_count = c.fetchone()["cnt"]
    trend = []
    for i in range(6,-1,-1):
        day = (datetime.now()-timedelta(days=i)).date().isoformat()
        c.execute("SELECT sentiment,COUNT(*) as cnt FROM predictions WHERE DATE(created_at)=? GROUP BY sentiment",(day,))
        dd = {r["sentiment"]:r["cnt"] for r in c.fetchall()}
        trend.append({"date":day,"positive":dd.get("positive",0),"negative":dd.get("negative",0)})
    hourly = []
    for h in range(23,-1,-1):
        dt   = datetime.now()-timedelta(hours=h)
        hour = dt.strftime("%Y-%m-%dT%H")
        c.execute("SELECT sentiment,COUNT(*) as cnt FROM predictions WHERE strftime('%Y-%m-%dT%H',created_at)=? GROUP BY sentiment",(hour,))
        hd = {r["sentiment"]:r["cnt"] for r in c.fetchall()}
        hourly.append({"hour":dt.strftime("%H:00"),"positive":hd.get("positive",0),"negative":hd.get("negative",0)})
    buckets = ["<50","50-60","60-70","70-80","80-90","90-100"]
    conf_dist = {b:0 for b in buckets}
    c.execute("SELECT confidence FROM predictions")
    for row in c.fetchall():
        pct = row["confidence"]*100
        if   pct < 50:  conf_dist["<50"]   += 1
        elif pct < 60:  conf_dist["50-60"]  += 1
        elif pct < 70:  conf_dist["60-70"]  += 1
        elif pct < 80:  conf_dist["70-80"]  += 1
        elif pct < 90:  conf_dist["80-90"]  += 1
        else:           conf_dist["90-100"] += 1
    c.execute("SELECT text FROM predictions ORDER BY id DESC LIMIT 200")
    all_text = " ".join(r["text"] for r in c.fetchall())
    wordcloud_data = extract_keywords(all_text, 60)
    c.execute("SELECT AVG(confidence) as avg_conf FROM predictions")
    avg_conf = c.fetchone()["avg_conf"] or 0
    conn.close()
    return jsonify({"total":total,"positive":counts.get("positive",0),"negative":counts.get("negative",0),
                    "today":today_count,"avg_conf":round(avg_conf*100,1),"trend":trend,"hourly":hourly,
                    "conf_dist":[{"bucket":b,"count":conf_dist[b]} for b in buckets],"wordcloud":wordcloud_data})

@app.route("/api/history")
def history():
    page             = int(request.args.get("page",1))
    limit            = min(int(request.args.get("limit",10)),100)
    sentiment_filter = request.args.get("sentiment","")
    search           = request.args.get("search","").strip()
    tag_filter       = request.args.get("tag","").strip()
    offset = (page-1)*limit
    conn = get_db(); c = conn.cursor()
    where_clauses, params = [], []
    if sentiment_filter in ("positive","negative"):
        where_clauses.append("sentiment=?"); params.append(sentiment_filter)
    if search:
        where_clauses.append("text LIKE ?"); params.append(f"%{search}%")
    if tag_filter:
        where_clauses.append("tags LIKE ?"); params.append(f"%{tag_filter}%")
    where_sql = ("WHERE "+" AND ".join(where_clauses)) if where_clauses else ""
    c.execute(f"SELECT COUNT(*) as cnt FROM predictions {where_sql}", params)
    total_rows = c.fetchone()["cnt"]
    c.execute(f"SELECT id,text,sentiment,confidence,emotions,note,tags,created_at FROM predictions {where_sql} ORDER BY id DESC LIMIT ? OFFSET ?",
              params+[limit,offset])
    rows = []
    for r in c.fetchall():
        rows.append({"id":r["id"],"text":r["text"][:100],"sentiment":r["sentiment"],
                     "confidence":round(r["confidence"]*100,1),"emotions":json.loads(r["emotions"] or "{}"),
                     "note":r["note"] or "","tags":r["tags"] or "",
                     "created_at":(r["created_at"] or "")[:19].replace("T"," ")})
    conn.close()
    return jsonify({"data":rows,"total":total_rows,"page":page,"pages":max(1,(total_rows+limit-1)//limit)})

@app.route("/api/alerts")
def get_alerts():
    conn = get_db(); c = conn.cursor()
    c.execute("SELECT * FROM alerts ORDER BY id DESC LIMIT 20")
    alerts = [dict(r) for r in c.fetchall()]
    c.execute("SELECT COUNT(*) as cnt FROM alerts WHERE seen=0")
    unseen = c.fetchone()["cnt"]
    conn.close()
    return jsonify({"alerts":alerts,"unseen":unseen})

@app.route("/api/alerts/mark-seen", methods=["POST"])
def mark_alerts_seen():
    conn = get_db(); conn.execute("UPDATE alerts SET seen=1"); conn.commit(); conn.close()
    return jsonify({"ok":True})

@app.route("/api/alerts/<int:alert_id>", methods=["DELETE"])
def delete_alert(alert_id):
    conn = get_db(); conn.execute("DELETE FROM alerts WHERE id=?",(alert_id,)); conn.commit(); conn.close()
    return jsonify({"deleted":alert_id})

@app.route("/api/delete/<int:pred_id>", methods=["DELETE"])
def delete_prediction(pred_id):
    conn = get_db(); conn.execute("DELETE FROM predictions WHERE id=?",(pred_id,)); conn.commit(); conn.close()
    return jsonify({"deleted":pred_id})

@app.route("/api/export")
def export_csv():
    conn = get_db(); c = conn.cursor()
    c.execute("SELECT id,text,sentiment,confidence,note,tags,created_at FROM predictions ORDER BY id DESC")
    rows = c.fetchall(); conn.close()
    lines = ["id,text,sentiment,confidence,note,tags,created_at"]
    for r in rows:
        t=str(r["text"]).replace('"','""'); n=str(r["note"] or "").replace('"','""'); g=str(r["tags"] or "").replace('"','""')
        lines.append(f'{r["id"]},"{t}",{r["sentiment"]},{round(r["confidence"]*100,1)},"{n}","{g}",{(r["created_at"] or "")[:19]}')
    return Response("\n".join(lines),mimetype="text/csv",
                    headers={"Content-Disposition":"attachment; filename=sentiment_export.csv"})

@app.route("/api/health")
def health():
    return jsonify({"status":"ok","model_loaded":model is not None})

if __name__ == "__main__":
    init_db()
    load_model()
    app.run(debug=True, port=5000)