from flask import Flask, render_template, request, jsonify
import pickle, re, math, string, os
from collections import Counter
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
import joblib

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "Models")

svm_model = joblib.load(os.path.join(MODELS_DIR, "svm_tuned_pipeline.pkl"))
lr_model = joblib.load(os.path.join(MODELS_DIR, "logistic_regression_tuned_pipeline.pkl"))
lstm_model = tf.keras.models.load_model(os.path.join(MODELS_DIR, "cyberbullying_lstm_tuned.h5"))
tokenizer = pickle.load(open(os.path.join(MODELS_DIR, "lstm_tokenizer.pkl"), "rb"))
label_encoder = pickle.load(open(os.path.join(MODELS_DIR, "lstm_label_encoder.pkl"), "rb"))
WORD_FREQ: Counter = pickle.load(open(os.path.join(MODELS_DIR, "word_freq.pkl"), "rb"))
BIGRAM_PROBS = pickle.load(open(os.path.join(MODELS_DIR, "bigram_probs.pkl"), "rb"))

LETTERS = string.ascii_lowercase
MAX_LEN = 100

def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#", "", text)
    text = re.sub(r"\d+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def edits1(word: str):
    splits = [(word[:i], word[i:]) for i in range(len(word) + 1)]
    deletes     = [L + R[1:]                 for L, R in splits if R]
    transposes  = [L + R[1] + R[0] + R[2:]   for L, R in splits if len(R) > 1]
    replaces    = [L + c + R[1:]             for L, R in splits if R for c in LETTERS]
    inserts     = [L + c + R                 for L, R in splits for c in LETTERS]
    return set(deletes + transposes + replaces + inserts)

def freq_score(w: str) -> float:
    return math.log(1 + WORD_FREQ.get(w, 0))

def bigram_score(prev_w: str | None, w: str, next_w: str | None) -> float:
    EPS = 1e-9
    s = 0.0
    if prev_w:
        s += math.log(BIGRAM_PROBS.get(prev_w, {}).get(w, EPS))
    if next_w:
        s += math.log(BIGRAM_PROBS.get(w, {}).get(next_w, EPS))
    return s

def suggest(word: str, prev_w: str | None, next_w: str | None, k: int = 5):
    w = word.lower()
    if w in WORD_FREQ:
        return []
    cands = [c for c in edits1(w) if c in WORD_FREQ]
    if not cands:
        cands2 = set()
        for e1 in edits1(w):
            cands2.update(edits1(e1))
        cands = [c for c in cands2 if c in WORD_FREQ]
    if not cands:
        return []

    scored = []
    for c in cands:
        s = freq_score(c) + bigram_score(prev_w, c, next_w)
        scored.append((s, c))
    scored.sort(reverse=True)
    return [c for _, c in scored[:k]]

#App routes
@app.route("/")
def home():
    return render_template("bullying.html")

@app.route("/bullying", methods=["GET", "POST"])
def bullying():
    text = ""
    result = ""
    color = "black"
    selected_model = "svm"  # default

    if request.method == "POST":
        text = request.form.get("text", "").strip()
        selected_model = request.form.get("model", "svm")

        if not text:
            result = "Please enter text."
            color = "black"

        else:
            cleaned = clean_text(text)

            if selected_model == "svm":
                pred = svm_model.predict([cleaned])[0]
                model_name = "SVM"

            elif selected_model == "logreg":
                pred = lr_model.predict([cleaned])[0]
                model_name = "Logistic Regression"

            elif selected_model == "lstm":
                seq = tokenizer.texts_to_sequences([cleaned])
                padded = pad_sequences(
                    seq, maxlen=MAX_LEN, padding="post", truncating="post"
                )
                pred_idx = np.argmax(lstm_model.predict(padded), axis=1)[0]
                pred = label_encoder.inverse_transform([pred_idx])[0]
                model_name = "LSTM"

            else:
                result = "Invalid model selection."
                return render_template(
                    "bullying.html",
                    text=text,
                    result=result,
                    color="black",
                    selected_model=selected_model
                )

            if pred == "not_cyberbullying" or pred == 0:
                result = f"✅ No cyberbullying detected. Model used: {model_name}"
                color = "green"
            else:
                result = f"🚫 Cyberbullying detected. Model used: {model_name}"
                color = "red"

    return render_template(
        "bullying.html",
        text=text,
        result=result,
        color=color,
        selected_model=selected_model
    )

@app.route("/spellcheck")
def spellcheck():
    return render_template("spellcheck.html")
    
WORD_RE = re.compile(r"\b[a-zA-Z]+\b")

@app.route("/check", methods=["POST"])
def check():
    data = request.get_json(force=True)
    text = (data.get("text") or "")[:500]

    items = []
    words = [(m.group(), m.start(), m.end()) for m in WORD_RE.finditer(text)]
    for i, (w, s, e) in enumerate(words):
        wl = w.lower()
        if wl in WORD_FREQ:
            continue
        prev_w = words[i-1][0].lower() if i > 0 else None
        next_w = words[i+1][0].lower() if i+1 < len(words) else None
        sugg = suggest(wl, prev_w, next_w, k=5)
        if sugg:
            items.append({
                "idx": len(items),
                "word": w,
                "start": s,
                "end": e,
                "suggestions": sugg
            })

    return jsonify({"items": items})

if __name__ == "__main__":
    app.run(debug=True)