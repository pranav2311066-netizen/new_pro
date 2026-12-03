"""
Web server that connects index.html to compare_asr_models.py.

Normally started by:  python setup_and_run.py
Or directly (inside the virtual environment):  python server.py
Then open http://127.0.0.1:5000

Long tasks run in a background thread as "jobs". The page starts a job, then asks
for its progress every second or two, so results appear model by model.
Only one job runs at a time because the models use a lot of memory.
"""
import contextlib
import json
import os
import shutil
import tempfile
import threading
import uuid
from pathlib import Path

print("Loading libraries (the first start can take a few minutes, please wait)...", flush=True)
import jiwer
from flask import Flask, abort, jsonify, request, send_from_directory

import compare_asr_models as cam

print("Libraries loaded.", flush=True)

BASE = Path(__file__).resolve().parent
os.chdir(BASE)  # result files (csv, chart) are written next to this script

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 ** 3  # 2 GB upload limit

RUN_LOCK = threading.Lock()
JOBS = {}
RESULT_FILES = {"asr_comparison_chart.png", "asr_comparison_results.csv", "asr_comparison_details.csv"}


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------
def family(entry):
    if "whisper" in entry["id"].lower():
        return "Whisper"
    return {
        "mms": "CTC, 1,000+ languages",
        "granite": "Conformer + LLM",
        "indic": "Conformer (Indian languages)",
    }.get(entry["backend"], "CTC")


def check_models(models, lang):
    if not models:
        return "Select at least one model."
    for m in models:
        e = cam.REGISTRY.get(m)
        if e is None:
            return f"Unknown model: {m}"
        if e["langs"] != "*" and lang not in e["langs"]:
            return f"{m} does not support language '{lang}'."
    return None


def new_job():
    jid = uuid.uuid4().hex[:12]
    JOBS[jid] = {"status": "queued", "message": "Waiting to start", "rows": [],
                 "log": "", "error": None, "table": None, "files": []}
    return jid, JOBS[jid]


def safe_suffix(filename):
    s = Path(filename or "").suffix[:10]
    return "".join(c for c in s if c.isalnum() or c == ".")


class LogWriter:
    """Collects printed text from compare_asr_models.main into the job log."""
    def __init__(self, job):
        self.job = job

    def write(self, text):
        self.job["log"] += text
        return len(text)

    def flush(self):
        pass


# ----------------------------------------------------------------------
# background jobs
# ----------------------------------------------------------------------
def run_compare(job, tmp, path, models, lang, reference):
    try:
        with RUN_LOCK:
            job["status"] = "running"
            job["message"] = "Reading the file"
            audio = cam.load_audio_file(path)
            duration = len(audio) / cam.SR
            ref_norm = cam.normalizer(reference) if reference.strip() else None

            for i, name in enumerate(models):
                job["message"] = (f"Running {name} ({i + 1}/{len(models)}). "
                                  "The first run downloads the model, which can take a while.")
                e = cam.REGISTRY[name]
                row = {"model": name, "transcript": None, "wer": None,
                       "time_s": None, "rtfx": None, "error": None}
                try:
                    texts, sec = cam.BACKENDS[e["backend"]](e, [audio], lang, 1)
                    row["transcript"] = texts[0]
                    row["time_s"] = round(float(sec), 1)
                    row["rtfx"] = round(float(duration / sec), 1)
                    if ref_norm:
                        row["wer"] = round(100 * float(jiwer.wer(ref_norm, cam.normalizer(texts[0]))), 2)
                except Exception as ex:
                    row["error"] = f"{type(ex).__name__}: {str(ex)[:200]}"
                finally:
                    cam.cleanup()
                job["rows"].append(row)
            job["status"] = "done"
            job["message"] = "Finished"
    except Exception as ex:
        job["status"] = "error"
        job["error"] = f"{type(ex).__name__}: {str(ex)[:300]}"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def run_benchmark(job, tmp, csv_path, models, lang, n):
    try:
        with RUN_LOCK:
            job["status"] = "running"
            job["message"] = "Running the benchmark. This can take a long time."
            argv = ["--language", lang, "--n", str(n), "--models", *models]
            if csv_path:
                argv = ["--csv", csv_path] + argv
            with contextlib.redirect_stdout(LogWriter(job)):
                table = cam.main(argv)
            job["table"] = json.loads(table.to_json(orient="records"))
            job["files"] = [f for f in sorted(RESULT_FILES) if (BASE / f).exists()]
            job["status"] = "done"
            job["message"] = "Finished"
    except SystemExit as ex:
        job["status"] = "error"
        job["error"] = str(ex)
    except Exception as ex:
        job["status"] = "error"
        job["error"] = f"{type(ex).__name__}: {str(ex)[:300]}"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ----------------------------------------------------------------------
# routes
# ----------------------------------------------------------------------
@app.get("/")
def index():
    return send_from_directory(BASE, "index.html")


@app.get("/api/models")
def models():
    lang = request.args.get("lang", "en")
    out = []
    for name, e in cam.REGISTRY.items():
        if e["langs"] == "*" or lang in e["langs"]:
            out.append({"name": name, "family": family(e), "default": bool(e["default"])})
    return jsonify(out)


@app.post("/api/compare")
def compare():
    f = request.files.get("file")
    lang = request.form.get("language", "en")
    selected = request.form.getlist("models")
    reference = request.form.get("reference", "")
    if f is None or not f.filename:
        return jsonify(error="Please choose a video or audio file."), 400
    problem = check_models(selected, lang)
    if problem:
        return jsonify(error=problem), 400

    tmp = tempfile.mkdtemp()
    path = os.path.join(tmp, "upload" + safe_suffix(f.filename))
    f.save(path)
    jid, job = new_job()
    threading.Thread(target=run_compare, args=(job, tmp, path, selected, lang, reference),
                     daemon=True).start()
    return jsonify(job_id=jid)


@app.post("/api/benchmark")
def benchmark():
    lang = request.form.get("language", "en")
    selected = request.form.getlist("models")
    try:
        n = max(5, min(1000, int(request.form.get("n", "100"))))
    except ValueError:
        n = 100
    f = request.files.get("csv")
    has_csv = f is not None and bool(f.filename)
    problem = check_models(selected, lang)
    if problem:
        return jsonify(error=problem), 400
    if not has_csv and lang != "en":
        return jsonify(error="Without a CSV the benchmark uses English LibriSpeech. "
                             "Choose English, or upload a CSV with audio_path and reference columns."), 400

    tmp = tempfile.mkdtemp()
    csv_path = None
    if has_csv:
        csv_path = os.path.join(tmp, "test_set.csv")
        f.save(csv_path)
    jid, job = new_job()
    threading.Thread(target=run_benchmark, args=(job, tmp, csv_path, selected, lang, n),
                     daemon=True).start()
    return jsonify(job_id=jid)


@app.get("/api/jobs/<job_id>")
def job_status(job_id):
    job = JOBS.get(job_id)
    if job is None:
        abort(404)
    return jsonify(job)


@app.get("/api/files/<name>")
def result_file(name):
    if name not in RESULT_FILES:
        abort(404)
    return send_from_directory(BASE, name)


if __name__ == "__main__":
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "5000"))
    print(f"Open http://{host}:{port} in your browser")
    app.run(host=host, port=port, threaded=True)
