import os
import json
import sqlite3
from datetime import datetime
from pathlib import Path
from flask import Flask, render_template, request, redirect, url_for, flash, send_file, jsonify
from werkzeug.utils import secure_filename
from analyzer import analyze_contract, compare_contracts, answer_contract_question, extract_text_from_file, create_pdf_report

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
REPORT_DIR = BASE_DIR / "reports"
DB_PATH = BASE_DIR / "legallens.db"
ALLOWED_EXTENSIONS = {"pdf", "docx", "txt"}
MAX_FILE_SIZE = 15 * 1024 * 1024

UPLOAD_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "change-this-development-secret")
app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_SIZE


def db_connect():
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    return con


def init_db():
    with db_connect() as con:
        con.execute("""
            CREATE TABLE IF NOT EXISTS analyses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                contract_type TEXT NOT NULL,
                created_at TEXT NOT NULL,
                risk_score INTEGER NOT NULL,
                risk_level TEXT NOT NULL,
                result_json TEXT NOT NULL,
                extracted_text TEXT NOT NULL
            )
        """)


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


@app.template_filter("pretty_date")
def pretty_date(value):
    try:
        return datetime.fromisoformat(value).strftime("%d %b %Y, %I:%M %p")
    except Exception:
        return value


@app.route("/")
def index():
    with db_connect() as con:
        total = con.execute("SELECT COUNT(*) FROM analyses").fetchone()[0]
        high = con.execute("SELECT COUNT(*) FROM analyses WHERE risk_level='High'").fetchone()[0]
        medium = con.execute("SELECT COUNT(*) FROM analyses WHERE risk_level='Medium'").fetchone()[0]
        recent = con.execute("SELECT id, filename, contract_type, created_at, risk_score, risk_level FROM analyses ORDER BY id DESC LIMIT 5").fetchall()
    return render_template("index.html", total=total, high=high, medium=medium, recent=recent)


@app.route("/analyze", methods=["POST"])
def analyze():
    uploaded = request.files.get("contract")
    contract_type = (request.form.get("contract_type") or "General Agreement").strip()
    if not uploaded or not uploaded.filename:
        flash("Please select a contract file.", "error")
        return redirect(url_for("index"))
    if not allowed_file(uploaded.filename):
        flash("Unsupported file type. Upload PDF, DOCX, or TXT.", "error")
        return redirect(url_for("index"))

    original_name = secure_filename(uploaded.filename)
    stored_name = f"{datetime.now().strftime('%Y%m%d%H%M%S%f')}_{original_name}"
    path = UPLOAD_DIR / stored_name
    uploaded.save(path)

    try:
        text = extract_text_from_file(path)
        if len(text.strip()) < 30:
            raise ValueError("Not enough text was found. If this is a scanned PDF, run OCR first or use a text-based PDF.")
        result = analyze_contract(text, contract_type)
        created_at = datetime.now().isoformat(timespec="seconds")
        with db_connect() as con:
            cur = con.execute(
                "INSERT INTO analyses (filename, contract_type, created_at, risk_score, risk_level, result_json, extracted_text) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (original_name, contract_type, created_at, result["risk_score"], result["risk_level"], json.dumps(result), text)
            )
            analysis_id = cur.lastrowid
        return redirect(url_for("results", analysis_id=analysis_id))
    except Exception as exc:
        if path.exists():
            path.unlink(missing_ok=True)
        flash(f"Could not analyze the document: {exc}", "error")
        return redirect(url_for("index"))


@app.route("/results/<int:analysis_id>")
def results(analysis_id):
    with db_connect() as con:
        row = con.execute("SELECT * FROM analyses WHERE id=?", (analysis_id,)).fetchone()
    if not row:
        flash("Analysis not found.", "error")
        return redirect(url_for("index"))
    result = json.loads(row["result_json"])
    return render_template("results.html", row=row, result=result)


@app.route("/history")
def history():
    with db_connect() as con:
        rows = con.execute("SELECT id, filename, contract_type, created_at, risk_score, risk_level FROM analyses ORDER BY id DESC").fetchall()
    return render_template("history.html", rows=rows)


@app.route("/compare", methods=["GET", "POST"])
def compare():
    comparison = None
    if request.method == "POST":
        file_a = request.files.get("contract_a")
        file_b = request.files.get("contract_b")
        if not file_a or not file_b or not file_a.filename or not file_b.filename:
            flash("Choose both contracts to compare.", "error")
            return redirect(url_for("compare"))
        if not allowed_file(file_a.filename) or not allowed_file(file_b.filename):
            flash("Both files must be PDF, DOCX, or TXT.", "error")
            return redirect(url_for("compare"))
        temp_a = UPLOAD_DIR / ("compare_a_" + secure_filename(file_a.filename))
        temp_b = UPLOAD_DIR / ("compare_b_" + secure_filename(file_b.filename))
        try:
            file_a.save(temp_a)
            file_b.save(temp_b)
            text_a = extract_text_from_file(temp_a)
            text_b = extract_text_from_file(temp_b)
            comparison = compare_contracts(text_a, text_b, file_a.filename, file_b.filename)
        except Exception as exc:
            flash(f"Comparison failed: {exc}", "error")
        finally:
            temp_a.unlink(missing_ok=True)
            temp_b.unlink(missing_ok=True)
    return render_template("compare.html", comparison=comparison)


@app.route("/ask/<int:analysis_id>", methods=["POST"])
def ask(analysis_id):
    payload = request.get_json(silent=True) or {}
    question = (payload.get("question") or "").strip()
    if not question:
        return jsonify({"error": "Enter a question."}), 400
    with db_connect() as con:
        row = con.execute("SELECT extracted_text FROM analyses WHERE id=?", (analysis_id,)).fetchone()
    if not row:
        return jsonify({"error": "Analysis not found."}), 404
    return jsonify(answer_contract_question(row["extracted_text"], question))


@app.route("/report/<int:analysis_id>")
def report(analysis_id):
    with db_connect() as con:
        row = con.execute("SELECT * FROM analyses WHERE id=?", (analysis_id,)).fetchone()
    if not row:
        flash("Analysis not found.", "error")
        return redirect(url_for("index"))
    result = json.loads(row["result_json"])
    output = REPORT_DIR / f"legallens_report_{analysis_id}.pdf"
    create_pdf_report(row["filename"], row["contract_type"], row["created_at"], result, output)
    return send_file(output, as_attachment=True, download_name=output.name)


@app.errorhandler(413)
def too_large(_error):
    flash("File is too large. Maximum upload size is 15 MB.", "error")
    return redirect(url_for("index"))


if __name__ == "__main__":
    init_db()
    app.run(debug=True)
