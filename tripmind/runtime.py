"""Select the project runtime before importing GPU or UI dependencies."""
from pathlib import Path
import os
import sys

ROOT = Path(__file__).resolve().parents[1]

def ensure_runtime():
    executable = ROOT / '.venv/bin/python'
    if executable.is_file() and Path(sys.prefix).resolve() != (ROOT / '.venv').resolve():
        os.execv(str(executable), [str(executable), *sys.orig_argv[1:]])
