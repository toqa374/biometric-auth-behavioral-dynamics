"""
app.py - Flask server for the CYSE 304 behavioural-biometrics demo.

Routes
------
GET  /              Demo UI
GET  /api/status    Enrollment state, baseline statistics, history
POST /api/enroll    Add a genuine stroke      {features, profile?, meta?}
POST /api/verify    Score a probe stroke      {features, profile?, threshold?, meta?}
POST /api/reset     Clear enrollment and history

State is held in memory (single demo user); restarting the server clears it.

Run:  python app.py        (HOST / PORT environment variables are respected)
"""

from __future__ import annotations

import logging
import os
import threading
from collections import deque
from datetime import datetime, timezone

from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import HTTPException

from biometric_engine import (
    BiometricEngine,
    NotEnrolledError,
    SampleValidationError,
)

app = Flask(__name__)
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0   # always serve fresh JS/CSS in the demo
app.config["JSON_SORT_KEYS"] = False

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("biometric-demo")

engine = BiometricEngine()
history: deque = deque(maxlen=50)
_history_id = 0
lock = threading.Lock()


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _log_event(mode: str, decision: str, score, threshold, note: str = "") -> dict:
    global _history_id
    _history_id += 1
    entry = {
        "id": _history_id,
        "timestamp": _now_iso(),
        "mode": mode,
        "decision": decision,
        "score": score,
        "threshold": threshold,
        "note": note,
    }
    history.appendleft(entry)
    return entry


def _body() -> dict:
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        raise SampleValidationError("Request body must be a JSON object.")
    return data


def _error(message: str, status: int, code: str):
    return jsonify({"ok": False, "error": message, "code": code}), status


def _full_status() -> dict:
    st = engine.status()
    st["history"] = list(history)
    return st


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/status", methods=["GET"])
def api_status():
    with lock:
        return jsonify({"ok": True, **_full_status()})


@app.route("/api/enroll", methods=["POST"])
def api_enroll():
    data = _body()
    with lock:
        engine.enroll(data.get("features"), data.get("profile"))
        n = engine.count
        _log_event("Enrollment", "ENROLLED", None, None, f"Sample {n}")
        message = f"Sample {n} enrolled."
        if n >= engine.target_samples:
            message += " Enrollment target reached - switch to Verify mode."
        elif n >= engine.min_samples:
            message += " You can verify now, or keep adding samples."
        return jsonify({"ok": True, "message": message, **_full_status()})


@app.route("/api/verify", methods=["POST"])
def api_verify():
    data = _body()
    threshold = data.get("threshold")
    if threshold is not None:
        try:
            threshold = float(threshold)
        except (TypeError, ValueError):
            raise SampleValidationError("Threshold must be a number between 1 and 99.")
        if not (1.0 <= threshold <= 99.0):
            raise SampleValidationError("Threshold must be between 1 and 99.")
    with lock:
        result = engine.verify(data.get("features"), threshold, data.get("profile"))
        _log_event("Verification", result["decision"], result["score"], result["threshold"])
        return jsonify({
            "ok": True,
            **result,
            "profile_mean": engine.status()["profile_mean"],
            "profile_std": engine.status()["profile_std"],
            "history": list(history),
        })


@app.route("/api/reset", methods=["POST"])
def api_reset():
    with lock:
        engine.reset()
        history.clear()
        return jsonify({"ok": True, "message": "Enrollment cleared.", **_full_status()})


# --------------------------------------------------------------------------- #
# Error handling (JSON for API routes)
# --------------------------------------------------------------------------- #
@app.errorhandler(SampleValidationError)
def handle_validation(err):
    return _error(str(err), 422, "invalid_sample")


@app.errorhandler(NotEnrolledError)
def handle_not_enrolled(err):
    return _error(str(err), 409, "not_enrolled")


@app.errorhandler(HTTPException)
def handle_http(err):
    if request.path.startswith("/api/"):
        return _error(err.description or err.name, err.code or 500, "http_error")
    return err


@app.errorhandler(Exception)
def handle_unexpected(err):
    log.exception("Unhandled error: %s", err)
    if request.path.startswith("/api/"):
        return _error("Internal server error. Check the server console.", 500, "server_error")
    return "Internal server error", 500


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "5050"))
    print(f"\n  Behavioural Biometrics demo  ->  http://{host if host != '0.0.0.0' else 'localhost'}:{port}\n")
    app.run(host=host, port=port, debug=False, threaded=True)
