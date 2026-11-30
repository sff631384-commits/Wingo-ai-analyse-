from flask import Flask, request, jsonify
from flask_cors import CORS
import requests
import os

app = Flask(__name__)
CORS(app)

@app.route("/", methods=["GET"])
def home():
    return jsonify({"status": "ok", "service": "WinGo AI Proxy"})

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    history = data.get("history", [])
    api_url = data.get("api_url") or os.environ.get("LLM_API_URL", "https://api.router.ai/v1/chat/completions")
    api_key = data.get("api_key") or os.environ.get("LLM_API_KEY", "")
    model = data.get("model") or os.environ.get("LLM_MODEL", "gpt-4o-mini")

    if not api_key:
        return jsonify({"error": "API key is missing"}), 400

    prompt = (
        "Analyze the following round history sequence and predict the next outcome "
        "(Big/Small or Red/Green/Violet with brief reasoning):\n" + str(history)
    )

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are a concise pattern analysis assistant."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.3,
    }

    try:
        resp = requests.post(api_url, headers=headers, json=payload, timeout=30)
        resp.raise_for_status()
        return jsonify(resp.json())
    except requests.RequestException as exc:
        return jsonify({"error": str(exc)}), 502

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
