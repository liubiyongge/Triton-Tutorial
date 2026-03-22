import json
import os
import sqlite3
from datetime import datetime, timezone

from config import DATA_DIR, DB_PATH

_connection: sqlite3.Connection | None = None


def get_db() -> sqlite3.Connection:
    global _connection
    if _connection is None:
        raise RuntimeError("Database not initialized. Call init_db() first.")
    return _connection


def init_db() -> None:
    global _connection
    os.makedirs(DATA_DIR, exist_ok=True)
    _connection = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    _connection.row_factory = sqlite3.Row
    _connection.execute("PRAGMA journal_mode=WAL")
    _connection.execute("PRAGMA foreign_keys=ON")
    _create_tables(_connection)


def close_db() -> None:
    global _connection
    if _connection is not None:
        _connection.close()
        _connection = None


def _create_tables(conn: sqlite3.Connection) -> None:
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS users (
            uid TEXT PRIMARY KEY,
            created_at TEXT NOT NULL DEFAULT (datetime('now')),
            last_seen_at TEXT NOT NULL DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS quiz_submissions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            uid TEXT NOT NULL,
            quiz_slug TEXT NOT NULL,
            score INTEGER NOT NULL,
            total INTEGER NOT NULL,
            answers_json TEXT NOT NULL DEFAULT '{}',
            submitted_at TEXT NOT NULL DEFAULT (datetime('now')),
            FOREIGN KEY (uid) REFERENCES users(uid)
        );

        CREATE TABLE IF NOT EXISTS code_submissions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            uid TEXT NOT NULL,
            problem_slug TEXT NOT NULL,
            code TEXT NOT NULL,
            status TEXT NOT NULL,
            passed_tests INTEGER,
            total_tests INTEGER,
            time_ms REAL NOT NULL DEFAULT 0,
            submitted_at TEXT NOT NULL DEFAULT (datetime('now')),
            FOREIGN KEY (uid) REFERENCES users(uid)
        );

        CREATE TABLE IF NOT EXISTS tutorial_progress (
            uid TEXT NOT NULL,
            tutorial_slug TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'viewed',
            first_viewed_at TEXT NOT NULL DEFAULT (datetime('now')),
            last_viewed_at TEXT NOT NULL DEFAULT (datetime('now')),
            PRIMARY KEY (uid, tutorial_slug),
            FOREIGN KEY (uid) REFERENCES users(uid)
        );

        CREATE INDEX IF NOT EXISTS idx_quiz_submissions_uid
            ON quiz_submissions(uid);
        CREATE INDEX IF NOT EXISTS idx_code_submissions_uid
            ON code_submissions(uid);
        CREATE INDEX IF NOT EXISTS idx_code_submissions_uid_slug
            ON code_submissions(uid, problem_slug);
    """)


# --------------- User CRUD ---------------

def upsert_user(uid: str) -> dict:
    conn = get_db()
    now = _now()
    conn.execute(
        "INSERT OR IGNORE INTO users (uid, created_at, last_seen_at) VALUES (?, ?, ?)",
        (uid, now, now),
    )
    conn.execute(
        "UPDATE users SET last_seen_at = ? WHERE uid = ?",
        (now, uid),
    )
    conn.commit()
    return get_user(uid)


def get_user(uid: str) -> dict | None:
    conn = get_db()
    row = conn.execute("SELECT * FROM users WHERE uid = ?", (uid,)).fetchone()
    return dict(row) if row else None


# --------------- Quiz Submissions ---------------

def save_quiz_submission(
    uid: str, quiz_slug: str, score: int, total: int, answers: dict
) -> dict:
    conn = get_db()
    cur = conn.execute(
        """INSERT INTO quiz_submissions (uid, quiz_slug, score, total, answers_json)
           VALUES (?, ?, ?, ?, ?)""",
        (uid, quiz_slug, score, total, json.dumps(answers)),
    )
    conn.commit()
    row = conn.execute(
        "SELECT * FROM quiz_submissions WHERE id = ?", (cur.lastrowid,)
    ).fetchone()
    return _quiz_row_to_dict(row)


def get_quiz_submissions(uid: str, quiz_slug: str | None = None) -> list[dict]:
    conn = get_db()
    if quiz_slug:
        rows = conn.execute(
            "SELECT * FROM quiz_submissions WHERE uid = ? AND quiz_slug = ? ORDER BY submitted_at DESC",
            (uid, quiz_slug),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM quiz_submissions WHERE uid = ? ORDER BY submitted_at DESC",
            (uid,),
        ).fetchall()
    return [_quiz_row_to_dict(r) for r in rows]


def get_best_quiz_scores(uid: str) -> dict[str, dict]:
    conn = get_db()
    rows = conn.execute(
        """SELECT quiz_slug, MAX(score) as best_score, total
           FROM quiz_submissions WHERE uid = ? GROUP BY quiz_slug""",
        (uid,),
    ).fetchall()
    return {r["quiz_slug"]: {"score": r["best_score"], "total": r["total"]} for r in rows}


# --------------- Code Submissions ---------------

def save_code_submission(
    uid: str,
    problem_slug: str,
    code: str,
    status: str,
    passed_tests: int | None,
    total_tests: int | None,
    time_ms: float,
) -> dict:
    conn = get_db()
    cur = conn.execute(
        """INSERT INTO code_submissions
           (uid, problem_slug, code, status, passed_tests, total_tests, time_ms)
           VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (uid, problem_slug, code, status, passed_tests, total_tests, time_ms),
    )
    conn.commit()
    row = conn.execute(
        "SELECT * FROM code_submissions WHERE id = ?", (cur.lastrowid,)
    ).fetchone()
    return dict(row)


def get_code_submissions(
    uid: str, problem_slug: str | None = None, limit: int = 20
) -> list[dict]:
    conn = get_db()
    if problem_slug:
        rows = conn.execute(
            "SELECT * FROM code_submissions WHERE uid = ? AND problem_slug = ? ORDER BY submitted_at DESC LIMIT ?",
            (uid, problem_slug, limit),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM code_submissions WHERE uid = ? ORDER BY submitted_at DESC LIMIT ?",
            (uid, limit),
        ).fetchall()
    return [dict(r) for r in rows]


# --------------- Tutorial Progress ---------------

def upsert_tutorial_progress(uid: str, tutorial_slug: str, status: str = "viewed") -> None:
    conn = get_db()
    now = _now()
    existing = conn.execute(
        "SELECT status FROM tutorial_progress WHERE uid = ? AND tutorial_slug = ?",
        (uid, tutorial_slug),
    ).fetchone()

    if existing is None:
        conn.execute(
            """INSERT INTO tutorial_progress (uid, tutorial_slug, status, first_viewed_at, last_viewed_at)
               VALUES (?, ?, ?, ?, ?)""",
            (uid, tutorial_slug, status, now, now),
        )
    else:
        # Don't downgrade from 'completed' to 'viewed'
        new_status = status if status == "completed" or existing["status"] != "completed" else "completed"
        conn.execute(
            "UPDATE tutorial_progress SET status = ?, last_viewed_at = ? WHERE uid = ? AND tutorial_slug = ?",
            (new_status, now, uid, tutorial_slug),
        )
    conn.commit()


def get_tutorial_progress(uid: str) -> list[dict]:
    conn = get_db()
    rows = conn.execute(
        "SELECT * FROM tutorial_progress WHERE uid = ? ORDER BY first_viewed_at",
        (uid,),
    ).fetchall()
    return [dict(r) for r in rows]


# --------------- Progress Summary ---------------

def get_user_progress_summary(uid: str) -> dict:
    conn = get_db()

    # Tutorial stats
    tut_rows = conn.execute(
        "SELECT status, COUNT(*) as cnt FROM tutorial_progress WHERE uid = ? GROUP BY status",
        (uid,),
    ).fetchall()
    tutorials_viewed = sum(r["cnt"] for r in tut_rows)
    tutorials_completed = sum(r["cnt"] for r in tut_rows if r["status"] == "completed")

    # Quiz stats
    quiz_count = conn.execute(
        "SELECT COUNT(DISTINCT quiz_slug) as cnt FROM quiz_submissions WHERE uid = ?",
        (uid,),
    ).fetchone()["cnt"]
    quiz_best = get_best_quiz_scores(uid)

    # Code stats
    code_total = conn.execute(
        "SELECT COUNT(*) as cnt FROM code_submissions WHERE uid = ?",
        (uid,),
    ).fetchone()["cnt"]
    problems_attempted = conn.execute(
        "SELECT COUNT(DISTINCT problem_slug) as cnt FROM code_submissions WHERE uid = ?",
        (uid,),
    ).fetchone()["cnt"]
    # A problem is "solved" if any submission has passed_tests == total_tests and total_tests > 0
    problems_solved = conn.execute(
        """SELECT COUNT(DISTINCT problem_slug) as cnt FROM code_submissions
           WHERE uid = ? AND passed_tests = total_tests AND total_tests > 0""",
        (uid,),
    ).fetchone()["cnt"]

    return {
        "tutorials_viewed": tutorials_viewed,
        "tutorials_completed": tutorials_completed,
        "quizzes_attempted": quiz_count,
        "quiz_best_scores": quiz_best,
        "problems_attempted": problems_attempted,
        "problems_solved": problems_solved,
        "code_submissions_count": code_total,
    }


# --------------- Helpers ---------------

def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def _quiz_row_to_dict(row: sqlite3.Row) -> dict:
    d = dict(row)
    d["answers"] = json.loads(d.pop("answers_json", "{}"))
    return d
