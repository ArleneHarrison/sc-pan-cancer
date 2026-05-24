"""Project-wide utilities."""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from pathlib import Path

PROJ = Path(os.environ.get("SC_RNA_PROJ", "/media/z/data_Ext4/sc_RNA"))
DATA = PROJ / "data"
RESULTS = PROJ / "results"
LOGS = PROJ / "logs"
MODELS = PROJ / "models"


def setup_logging(name: str) -> logging.Logger:
    LOGS.mkdir(parents=True, exist_ok=True)
    log = logging.getLogger(name)
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("[%(asctime)s] [%(name)s] %(levelname)s %(message)s",
                            datefmt="%H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    log.addHandler(sh)
    fh = logging.FileHandler(LOGS / f"{name}.log", mode="a")
    fh.setFormatter(fmt)
    log.addHandler(fh)
    return log


def mark_done(stage: str) -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    (LOGS / f".done_{stage}").write_text(f"{time.strftime('%Y-%m-%d %H:%M:%S')}\n")


def is_done(stage: str) -> bool:
    return (LOGS / f".done_{stage}").exists()


def manifest_write(name: str, payload: dict) -> None:
    (RESULTS / f"_manifest_{name}.json").write_text(json.dumps(payload, indent=2, default=str))
