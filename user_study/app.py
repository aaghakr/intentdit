"""
IntentDiT user study (Flask + SQLite).

Part A - protocol-matched pairwise preference
    Quality trials compare image-only IntentDiT with LayoutDiT. Instruction trials
    compare text-conditioned IntentDiT with a genuine text-conditioned baseline.
    Side order is randomized and ties are allowed.

Part B - severity rating
    The participant sees 5 prepared layout-failure exemplars per category:
        subject_occlusion, illegible_text, element_overlap,
        underlay_misalignment, count_mismatch.
    They rate severity on a 1-7 scale. This validates the paper's claim
    that Occlusion and Readability are the most design-critical metrics.

Consent
    Every participant first sees the participant information sheet and consent form
    (templates/_consent_body.html, filled from consent_config.json). Nothing is
    stored until all consent statements are checked and "I agree" is pressed. The
    participants row records the consent version, the SHA-256 of the exact consent
    text shown, the time and the statements agreed to; the text itself is archived
    once under data/consent_versions/<sha256>.html. Declining stores nothing.
    Participants can withdraw during the session (/withdraw deletes their rows) or
    later by quoting their participant ID to the contact person.

Storage
    SQLite database at $INTENTDIT_USER_STUDY_DB (default user_study/data/study.sqlite).
    The app refuses to open a database that already holds participants without a
    consent record (the July 2026 pilot), so new sessions never mix with it.
    Each response is a row tagged with participant_id, criterion, image_id,
    rendered_paths (a/b/c), choice, latency, free-form rationale.

Aggregation
    See user_study/aggregate_results.py and hierarchical_bootstrap.py.

Usage
-----
1. Render layouts (one per method) into user_study/data/renders/<method>/<image>.png
   using user_study/render_for_study.py.
2. Build the stimuli and manifest from the reported model outputs:
       python user_study/build_stimuli.py
3. Launch:
       FLASK_ENV=production python user_study/app.py --port 5000

The app supports Prolific completion-code redirect via ?prolific_pid= query parameter.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import random
import sqlite3
import time
from pathlib import Path
from typing import Any

from flask import (Flask, abort, g, jsonify, redirect, render_template,
                   request, send_from_directory, session, url_for)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
DB = Path(os.environ.get("INTENTDIT_USER_STUDY_DB", DATA / "study.sqlite"))
MANIFEST = DATA / "manifest.json"
CONSENT_CONFIG = Path(os.environ.get("INTENTDIT_USER_STUDY_CONSENT", ROOT / "consent_config.json"))
CONSENT_ARCHIVE = DATA / "consent_versions"
# Every statement must be checked before the study starts (name -> label shown).
CONSENT_ITEMS = {
    "read_info": "I have read and understood the participant information above, "
                 "and I have had the opportunity to ask questions.",
    "adult": "I am 18 years of age or older.",
    "voluntary": "I understand that my participation is voluntary and that I can stop "
                 "at any time, and withdraw my responses as described above, without "
                 "giving a reason and without any disadvantage.",
    "data_use": "I agree that my anonymous responses are stored and used for this "
                "research, reported in aggregate in scientific publications, and "
                "shared in anonymized form as described above.",
}
REQUIRED_CONFIG = ["study_title", "consent_version", "institution", "investigators",
                   "contact_name", "contact_email", "ethics_statement",
                   "compensation", "data_sharing", "withdrawal_deadline"]

PART_B_CATEGORIES = ["subject_occlusion", "illegible_text",
                     "element_overlap", "underlay_misalignment", "count_mismatch"]
# Trial counts come from manifest.json. Each participant gets their own random trial
# order and, for the compared trials, their own left/right assignment with IntentDiT on
# the left in exactly half of each criterion's trials. Attention checks keep their sides
# and are spread through Part A.

app = Flask(__name__,
            template_folder=str(ROOT / "templates"),
            static_folder=str(ROOT / "static"))
app.secret_key = os.environ.get("INTENTDIT_USER_STUDY_KEY", "dev-secret-change-me")
# The information sheet says the app does not keep IP addresses: silence the
# per-request access log of the development server, which prints them.
logging.getLogger("werkzeug").setLevel(logging.WARNING)


def load_consent_config() -> tuple[dict[str, Any], list[str]]:
    """Return the consent configuration and the list of fields still to be filled."""
    cfg: dict[str, Any] = {}
    if CONSENT_CONFIG.exists():
        with open(CONSENT_CONFIG) as f:
            cfg = json.load(f)
    missing = [k for k in REQUIRED_CONFIG
               if not str(cfg.get(k, "")).strip() or "TODO" in str(cfg.get(k, ""))]
    return cfg, missing


def part_sizes() -> tuple[int, int]:
    m = load_manifest()
    return len(m.get("part_a") or []), len(m.get("part_b") or [])


def make_schedule(manifest: dict[str, Any], rng: random.Random) -> dict[str, list[int]]:
    items = manifest.get("part_a") or []
    main = [i for i, it in enumerate(items) if it.get("criterion") != "attention"]
    att = [i for i, it in enumerate(items) if it.get("criterion") == "attention"]
    rng.shuffle(main)
    rng.shuffle(att)
    order = list(main)
    for k, a in enumerate(att, 1):  # spread checks evenly through the sequence
        order.insert(round(k * len(order) / (len(att) + 1)), a)
    flip = [0] * len(items)
    for crit in sorted({it.get("criterion") for it in items} - {"attention"}):
        idx = [i for i, it in enumerate(items) if it.get("criterion") == crit]
        rng.shuffle(idx)
        for i in idx[: len(idx) // 2 + (rng.random() < 0.5 if len(idx) % 2 else 0)]:
            flip[i] = 1
    b_order = list(range(len(manifest.get("part_b") or [])))
    rng.shuffle(b_order)
    return {"a_order": order, "a_flip": flip, "b_order": b_order}


def study_minutes(n_a: int, n_b: int) -> int:
    # Pilot medians: 4.6 s per pairwise trial and 7.9 s per rating; allow ~3x for reading.
    return max(10, int(round((n_a * 12 + n_b * 20) / 60 / 5.0)) * 5)


def render_consent_body(cfg: dict[str, Any], n_a: int, n_b: int) -> str:
    return render_template("_consent_body.html", cfg=cfg, items=CONSENT_ITEMS,
                           n_a=n_a, n_b=n_b, minutes=study_minutes(n_a, n_b))


def get_db() -> sqlite3.Connection:
    if "db" not in g:
        DATA.mkdir(parents=True, exist_ok=True)
        g.db = sqlite3.connect(str(DB))
        g.db.row_factory = sqlite3.Row
        g.db.executescript(
            """
            CREATE TABLE IF NOT EXISTS participants (
                id TEXT PRIMARY KEY,
                designer INTEGER NOT NULL,
                prolific_pid TEXT,
                created_iso TEXT NOT NULL,
                consent_version TEXT,
                consent_sha256 TEXT,
                consent_iso TEXT,
                consent_items TEXT
            );
            CREATE TABLE IF NOT EXISTS responses_a (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                participant TEXT NOT NULL,
                trial INTEGER NOT NULL,
                image_id TEXT NOT NULL,
                left_method TEXT NOT NULL,
                right_method TEXT NOT NULL,
                criterion TEXT NOT NULL DEFAULT 'quality',
                prompt TEXT,
                choice TEXT NOT NULL,        -- 'left' | 'right' | 'tie'
                latency_ms INTEGER,
                rationale TEXT,
                created_iso TEXT NOT NULL,
                FOREIGN KEY(participant) REFERENCES participants(id)
            );
            CREATE TABLE IF NOT EXISTS responses_b (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                participant TEXT NOT NULL,
                category TEXT NOT NULL,
                example_id TEXT NOT NULL,
                severity INTEGER NOT NULL,
                latency_ms INTEGER,
                created_iso TEXT NOT NULL,
                FOREIGN KEY(participant) REFERENCES participants(id)
            );
            """
        )
        pcols = {row["name"] for row in g.db.execute("PRAGMA table_info(participants)").fetchall()}
        for col in ("consent_version", "consent_sha256", "consent_iso", "consent_items"):
            if col not in pcols:
                g.db.execute(f"ALTER TABLE participants ADD COLUMN {col} TEXT")
        columns = {
            row["name"] for row in g.db.execute("PRAGMA table_info(responses_a)").fetchall()
        }
        if "criterion" not in columns:
            g.db.execute("ALTER TABLE responses_a ADD COLUMN criterion TEXT NOT NULL DEFAULT 'quality'")
        if "prompt" not in columns:
            g.db.execute("ALTER TABLE responses_a ADD COLUMN prompt TEXT")
        g.db.commit()
    return g.db


@app.teardown_appcontext
def close_db(_exc=None):
    db = g.pop("db", None)
    if db is not None:
        db.close()


def load_manifest() -> dict[str, Any]:
    if not MANIFEST.exists():
        return {"part_a": [], "part_b": []}
    with open(MANIFEST) as f:
        return json.load(f)


def check_database(path: Path) -> None:
    """Refuse a database that holds participants without a consent record."""
    if not path.exists():
        return
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "participants" not in tables:
            return
        cols = {r[1] for r in con.execute("PRAGMA table_info(participants)")}
        n = con.execute("SELECT COUNT(*) FROM participants").fetchone()[0]
        n_bad = n if "consent_iso" not in cols else con.execute(
            "SELECT COUNT(*) FROM participants WHERE consent_iso IS NULL").fetchone()[0]
    finally:
        con.close()
    if n_bad:
        raise SystemExit(
            f"{path} holds {n_bad} participant(s) without a consent record (the pilot "
            "data). Point INTENTDIT_USER_STUDY_DB (or --db) at a new file, e.g. "
            "user_study/data/study_consented.sqlite.")


def _consent_given() -> bool:
    return bool(session.get("consent"))


@app.route("/")
def consent():
    n_a, n_b = part_sizes()
    cfg, missing = load_consent_config()
    body = render_consent_body(cfg, n_a, n_b)
    return render_template("consent.html", body=body, items=CONSENT_ITEMS,
                           missing=missing, error=request.args.get("error"),
                           prolific_pid=request.args.get("prolific_pid", ""))


@app.route("/consent", methods=["POST"])
def consent_submit():
    if request.form.get("decision") != "agree":
        session.clear()
        return render_template("declined.html")
    cfg, missing = load_consent_config()
    if missing:
        abort(503, "The consent form is not configured yet; the study is not open.")
    agreed = {k: request.form.get(k) == "yes" for k in CONSENT_ITEMS}
    if not all(agreed.values()):
        return redirect(url_for("consent", error="all",
                                prolific_pid=request.form.get("prolific_pid") or None))
    n_a, n_b = part_sizes()
    body = render_consent_body(cfg, n_a, n_b)
    sha = hashlib.sha256(body.encode("utf-8")).hexdigest()
    CONSENT_ARCHIVE.mkdir(parents=True, exist_ok=True)
    snap = CONSENT_ARCHIVE / f"{sha}.html"
    if not snap.exists():
        snap.write_text(render_template("consent_copy.html", body=body, items=CONSENT_ITEMS,
                                        version=cfg["consent_version"], sha=sha))
    session.clear()
    session["consent"] = {"version": str(cfg["consent_version"]), "sha256": sha,
                          "iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                          "items": sorted(k for k, v in agreed.items() if v)}
    session["prolific_pid"] = request.form.get("prolific_pid") or None
    return redirect(url_for("index"))


@app.route("/consent/copy")
def consent_copy():
    """Printable copy of the information sheet and consent form."""
    n_a, n_b = part_sizes()
    cfg, _ = load_consent_config()
    body = render_consent_body(cfg, n_a, n_b)
    return render_template("consent_copy.html", body=body, items=CONSENT_ITEMS,
                           version=cfg.get("consent_version", ""),
                           sha=hashlib.sha256(body.encode("utf-8")).hexdigest())


@app.route("/intro")
def index():
    if not _consent_given():
        return redirect(url_for("consent"))
    n_a, n_b = part_sizes()
    return render_template("index.html",
                           part_a_size=n_a,
                           part_b_size=n_b,
                           manifest_n_a=n_a,
                           manifest_n_b=n_b)


@app.route("/start", methods=["POST"])
def start():
    if not _consent_given():
        return redirect(url_for("consent"))
    if session.get("participant"):
        return redirect(url_for("part_a"))
    c = session["consent"]
    designer = 1 if request.form.get("designer") == "yes" else 0
    prolific_pid = session.get("prolific_pid")
    pid = f"P{int(time.time() * 1000)}{random.randint(0, 999):03d}"
    db = get_db()
    db.execute(
        "INSERT INTO participants (id, designer, prolific_pid, created_iso, consent_version, "
        "consent_sha256, consent_iso, consent_items) "
        "VALUES (?, ?, ?, datetime('now'), ?, ?, ?, ?)",
        (pid, designer, prolific_pid, c["version"], c["sha256"], c["iso"], json.dumps(c["items"])),
    )
    db.commit()
    session["participant"] = pid
    session.update(make_schedule(load_manifest(), random.SystemRandom()))
    session["designer"] = designer
    session["a_idx"] = 0
    session["b_idx"] = 0
    session["t0"] = time.time()
    return redirect(url_for("part_a"))


def _require_participant():
    pid = session.get("participant")
    if not pid or not _consent_given():
        abort(403, "session expired - please return to / and start over.")
    return pid


@app.route("/part_a", methods=["GET"])
def part_a():
    pid = _require_participant()
    manifest = load_manifest()
    items = manifest["part_a"]
    if not items:
        return render_template("setup_incomplete.html",
                               reason="part_a",
                               pid=pid)
    idx = session.get("a_idx", 0)
    order = session.get("a_order") or list(range(len(items)))
    if idx >= len(order):
        return redirect(url_for("part_b"))
    item = dict(items[order[idx]])
    if (session.get("a_flip") or [0] * len(items))[order[idx]]:
        item["left_method"], item["right_method"] = item["right_method"], item["left_method"]
        item["left_render"], item["right_render"] = item["right_render"], item["left_render"]
    return render_template("part_a.html",
                           item=item, idx=idx + 1, total=len(order),
                           pid=pid)


@app.route("/part_a", methods=["POST"])
def submit_a():
    pid = _require_participant()
    idx = session.get("a_idx", 0)
    db = get_db()
    db.execute(
        "INSERT INTO responses_a (participant, trial, image_id, left_method, right_method, "
        "criterion, prompt, choice, latency_ms, rationale, created_iso) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'))",
        (
            pid, idx,
            request.form["image_id"], request.form["left_method"], request.form["right_method"],
            request.form["criterion"], request.form.get("prompt", ""),
            request.form["choice"],
            int(request.form.get("latency_ms", 0) or 0),
            request.form.get("rationale", ""),
        ),
    )
    db.commit()
    session["a_idx"] = idx + 1
    return redirect(url_for("part_a"))


@app.route("/part_b", methods=["GET"])
def part_b():
    pid = _require_participant()
    manifest = load_manifest()
    items = manifest["part_b"]
    if not items:
        return render_template("setup_incomplete.html",
                               reason="part_b",
                               pid=pid)
    idx = session.get("b_idx", 0)
    order = session.get("b_order") or list(range(len(items)))
    if idx >= len(order):
        return redirect(url_for("done"))
    item = items[order[idx]]
    return render_template("part_b.html",
                           item=item, idx=idx + 1, total=len(order), pid=pid)


@app.route("/part_b", methods=["POST"])
def submit_b():
    pid = _require_participant()
    idx = session.get("b_idx", 0)
    db = get_db()
    db.execute(
        "INSERT INTO responses_b (participant, category, example_id, severity, latency_ms, created_iso) "
        "VALUES (?, ?, ?, ?, ?, datetime('now'))",
        (
            pid,
            request.form["category"], request.form["example_id"],
            int(request.form["severity"]),
            int(request.form.get("latency_ms", 0) or 0),
        ),
    )
    db.commit()
    session["b_idx"] = idx + 1
    return redirect(url_for("part_b"))


@app.route("/done")
def done():
    pid = session.get("participant", "")
    cfg, _ = load_consent_config()
    return render_template("done.html", pid=pid, cfg=cfg,
                           prolific_url=os.environ.get("PROLIFIC_COMPLETION_URL"))


@app.route("/withdraw", methods=["GET"])
def withdraw():
    pid = session.get("participant")
    if not pid:
        return redirect(url_for("consent"))
    cfg, _ = load_consent_config()
    return render_template("withdraw.html", pid=pid, cfg=cfg)


@app.route("/withdraw", methods=["POST"])
def withdraw_submit():
    pid = session.get("participant")
    if pid and request.form.get("confirm") == "yes":
        db = get_db()
        db.execute("DELETE FROM responses_a WHERE participant = ?", (pid,))
        db.execute("DELETE FROM responses_b WHERE participant = ?", (pid,))
        db.execute("DELETE FROM participants WHERE id = ?", (pid,))
        db.commit()
        session.clear()
        return render_template("withdrawn.html")
    return redirect(request.form.get("back") or url_for("part_a"))


@app.route("/renders/<path:p>")
def serve_render(p):
    # Pairwise stimuli: data/renders/<method>/<file>.png
    # Part B failures: manifest uses paths like failures/<cat>/<file>.png under data/failures/
    if p.startswith("failures/"):
        return send_from_directory(DATA, p)
    return send_from_directory(DATA / "renders", p)


@app.route("/health")
def health():
    return jsonify({"ok": True, "n_participants": _row_count("participants"),
                    "n_a": _row_count("responses_a"), "n_b": _row_count("responses_b")})


def _row_count(table: str) -> int:
    db = get_db()
    return db.execute(f"SELECT COUNT(*) AS c FROM {table}").fetchone()["c"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=5000)
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--debug", action="store_true")
    p.add_argument("--db", default=None, help="SQLite file for this session (overrides $INTENTDIT_USER_STUDY_DB)")
    args = p.parse_args()
    global DB
    if args.db:
        DB = Path(args.db)
    check_database(DB)
    cfg, missing = load_consent_config()
    if missing:
        print(f"[consent] {CONSENT_CONFIG} is missing or has unfilled fields: {', '.join(missing)}. "
              "The consent page will show a draft notice and the study cannot be started.")
    print(f"[study] database: {DB}")
    app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
