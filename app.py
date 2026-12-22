import os
import json
import pickle
from flask import Flask, render_template, request, jsonify

from preprocess import clean_text, extract_suspicious_signals
from file_reader import extract_text_from_file, parse_csv_bytes

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(__name__, template_folder=os.path.join(BASE_DIR, "templates"))
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB max upload

with open(os.path.join(BASE_DIR, "model.pkl"), "rb") as f:
    MODEL = pickle.load(f)

with open(os.path.join(BASE_DIR, "vectorizer.pkl"), "rb") as f:
    VECTORIZER = pickle.load(f)

METRICS = {"accuracy": 100.0, "total_emails": 531, "best_model": "Multinomial Naive Bayes"}
metrics_path = os.path.join(BASE_DIR, "metrics.json")
if os.path.exists(metrics_path):
    with open(metrics_path, "r", encoding="utf-8") as f:
        METRICS = json.load(f)


def predict_email(text: str) -> dict:
    cleaned = clean_text(text)
    vec = VECTORIZER.transform([cleaned])
    pred = int(MODEL.predict(vec)[0])
    proba = MODEL.predict_proba(vec)[0]
    spam_prob = float(proba[1] * 100)
    real_prob = float(proba[0] * 100)
    confidence = spam_prob if pred == 1 else real_prob
    signals = extract_suspicious_signals(text)
    return {
        "prediction": pred,
        "label": "Fake / Spam Gmail" if pred == 1 else "Real / Safe Gmail",
        "confidence": round(confidence, 1),
        "spam_prob": round(spam_prob, 1),
        "real_prob": round(real_prob, 1),
        "cleaned": cleaned,
        "signals": signals,
    }


@app.route("/")
def index():
    return render_template("index.html", metrics=METRICS)


@app.route("/api/scan-text", methods=["POST"])
def api_scan_text():
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"error": "Kripya pehle koi email text likhein ya paste karein."}), 400
    result = predict_email(text)
    result["source"] = "Pasted Email Text"
    result["preview"] = text[:65].replace("\n", " ")
    return jsonify(result)


@app.route("/api/scan-file", methods=["POST"])
def api_scan_file():
    if "file" not in request.files:
        return jsonify({"error": "Koi file upload nahi hui."}), 400
    uploaded = request.files["file"]
    if not uploaded or not uploaded.filename:
        return jsonify({"error": "Valid file select karein."}), 400

    try:
        raw_bytes = uploaded.read()
        extracted_text, meta = extract_text_from_file(uploaded.filename, raw_bytes)
        if not extracted_text.strip():
            return jsonify({"error": "Is file me readable text nahi mila."}), 400
        result = predict_email(extracted_text)
        result["source"] = meta["filename"]
        result["meta"] = meta
        result["preview"] = extracted_text[:65].replace("\n", " ")
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/api/scan-csv", methods=["POST"])
def api_scan_csv():
    if "file" not in request.files:
        return jsonify({"error": "CSV file upload karein."}), 400
    uploaded = request.files["file"]
    if not uploaded or not uploaded.filename.lower().endswith(".csv"):
        return jsonify({"error": "Sirf .csv file upload karein."}), 400

    try:
        headers, rows = parse_csv_bytes(uploaded.read())
        if not headers or not rows:
            return jsonify({"error": "CSV file khaali hai."}), 400

        text_col = None
        for candidate in ["message", "email", "text", "body", "content"]:
            for h in headers:
                if h.strip().lower() == candidate:
                    text_col = h
                    break
            if text_col:
                break
        if not text_col:
            text_col = headers[-1]

        results = []
        spam_count = 0
        for row in rows[:500]:
            msg = str(row.get(text_col, "") or "")
            res = predict_email(msg)
            if res["prediction"] == 1:
                spam_count += 1
            results.append({
                "message": msg[:120],
                "prediction": res["label"],
                "confidence": f"{res['confidence']}%",
            })

        return jsonify({
            "column_used": text_col,
            "total": len(results),
            "spam_count": spam_count,
            "real_count": len(results) - spam_count,
            "results": results,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
