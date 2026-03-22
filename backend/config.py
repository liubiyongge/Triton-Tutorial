import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
CONTENT_DIR = BASE_DIR / "content"
TUTORIALS_DIR = CONTENT_DIR / "tutorials"
PROBLEMS_DIR = CONTENT_DIR / "problems"
QUIZZES_DIR = CONTENT_DIR / "quizzes"

DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "triton.db"

EXEC_TIMEOUT = 30
EXEC_MAX_MEMORY_MB = 4096
EXEC_MAX_FILE_SIZE_MB = 10
EXEC_MAX_CODE_SIZE = 10240  # 10KB
EXEC_MAX_QUEUE_DEPTH = 5
EXEC_TEMP_DIR = "/tmp/triton_exec"

ALLOWED_LANGS = ["en-US", "zh-CN"]
DEFAULT_LANG = "en-US"
