# ===== market_upbit UI scaffold generator (PowerShell) =====
$ErrorActionPreference = "Stop"

# folders
New-Item -ItemType Directory -Force -Path "app","app\templates","bots","data","data\results" | Out-Null

# requirements.txt
@"
fastapi
uvicorn
jinja2
python-multipart
pandas
numpy
matplotlib
tqdm
pyupbit
pyarrow
"@ | Set-Content -Encoding UTF8 "requirements.txt"

# app/runner.py
@"
import os
import signal
import subprocess
from pathlib import Path
from typing import Optional

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)

PID_FILE = DATA_DIR / "bot.pid"
LOG_FILE = DATA_DIR / "app.log"


def is_running() -> bool:
    if not PID_FILE.exists():
        return False
    try:
        pid = int(PID_FILE.read_text().strip())
    except Exception:
        return False

    try:
        os.kill(pid, 0)
        return True
    except Exception:
        return False


def start_bot(paper: bool = True) -> str:
    if is_running():
        return "already_running"

    bot_path = BASE_DIR / "bots" / "live_bot_stub.py"
    python_exe = os.environ.get("PYTHON", "python")

    cmd = [python_exe, str(bot_path)]
    cmd.append("--paper" if paper else "--real")

    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write("\n" + "=" * 70 + "\n")
        f.write("START BOT\n")

    proc = subprocess.Popen(
        cmd,
        cwd=str(BASE_DIR),
        stdout=open(LOG_FILE, "a", encoding="utf-8"),
        stderr=open(LOG_FILE, "a", encoding="utf-8"),
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
    )
    PID_FILE.write_text(str(proc.pid))
    return "started"


def stop_bot() -> str:
    if not PID_FILE.exists():
        return "not_running"

    try:
        pid = int(PID_FILE.read_text().strip())
    except Exception:
        PID_FILE.unlink(missing_ok=True)
        return "not_running"

    try:
        os.kill(pid, signal.SIGTERM)
    except Exception:
        pass

    PID_FILE.unlink(missing_ok=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write("STOP BOT\n")
    return "stopped"


def tail_log(n_lines: int = 200) -> str:
    if
