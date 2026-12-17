"""
SQLite Database & Image Storage Module for WoundAI.

Stores wound observation records in a local SQLite database and saves
original and processed images on disk so records persist across restarts.
"""

import os
import sqlite3
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

BASE_DATA_DIR = Path("data")
DEFAULT_DB_PATH = BASE_DATA_DIR / "woundai.db"
DEFAULT_IMAGES_DIR = BASE_DATA_DIR / "images"


def init_db(
    db_path: Path = DEFAULT_DB_PATH,
    images_dir: Path = DEFAULT_IMAGES_DIR,
) -> None:
    """Create the database directory, images directory, and observations table."""
    db_path = Path(db_path)
    images_dir = Path(images_dir)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS observations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                patient_id TEXT NOT NULL,
                wound_id TEXT NOT NULL,
                observation_date TEXT NOT NULL,
                wound_category TEXT,
                area_px REAL NOT NULL,
                perimeter_px REAL NOT NULL,
                width_px REAL NOT NULL,
                height_px REAL NOT NULL,
                calibrated INTEGER NOT NULL DEFAULT 0,
                area_cm2 REAL,
                perimeter_cm REAL,
                width_cm REAL,
                height_cm REAL,
                segmentation_method TEXT,
                redness_score REAL,
                monitoring_status TEXT,
                is_synthetic INTEGER NOT NULL DEFAULT 0,
                original_image_path TEXT NOT NULL,
                processed_image_path TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        # Safe schema migration for existing databases without losing records
        existing_cols = {
            row[1] for row in conn.execute("PRAGMA table_info(observations)").fetchall()
        }
        if "redness_score" not in existing_cols:
            conn.execute("ALTER TABLE observations ADD COLUMN redness_score REAL")
        if "monitoring_status" not in existing_cols:
            conn.execute("ALTER TABLE observations ADD COLUMN monitoring_status TEXT")
        conn.commit()


def _save_rgb_image(rgb_array: np.ndarray, directory: Path, prefix: str) -> str:
    """Save an RGB NumPy array as a PNG file and return its path as a string."""
    directory.mkdir(parents=True, exist_ok=True)
    filename = f"{prefix}_{uuid.uuid4().hex[:10]}.png"
    filepath = directory / filename
    Image.fromarray(rgb_array).save(filepath, format="PNG")
    return str(filepath)


def save_observation(
    patient_id: str,
    wound_id: str,
    observation_date: str,
    wound_category: str,
    measurements: Dict[str, Any],
    original_rgb: np.ndarray,
    processed_rgb: np.ndarray,
    segmentation_method: str = "OpenCV Automatic Color & Contour Segmentation",
    is_synthetic: bool = False,
    monitoring_status: Optional[str] = None,
    db_path: Path = DEFAULT_DB_PATH,
    images_dir: Path = DEFAULT_IMAGES_DIR,
) -> int:
    """Save a wound observation and its images to SQLite. Returns the new record ID."""
    init_db(db_path=db_path, images_dir=images_dir)

    safe_tag = f"{patient_id}_{wound_id}".replace(" ", "_")
    orig_path = _save_rgb_image(original_rgb, Path(images_dir), f"{safe_tag}_orig")
    proc_path = _save_rgb_image(processed_rgb, Path(images_dir), f"{safe_tag}_proc")
    created_at = datetime.now().isoformat(timespec="seconds")

    with sqlite3.connect(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO observations (
                patient_id, wound_id, observation_date, wound_category,
                area_px, perimeter_px, width_px, height_px,
                calibrated, area_cm2, perimeter_cm, width_cm, height_cm,
                segmentation_method, redness_score, monitoring_status, is_synthetic,
                original_image_path, processed_image_path, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                patient_id.strip(),
                wound_id.strip(),
                observation_date,
                wound_category,
                float(measurements["area_px"]),
                float(measurements["perimeter_px"]),
                float(measurements["width_px"]),
                float(measurements["height_px"]),
                1 if measurements.get("calibrated") else 0,
                measurements.get("area_cm2"),
                measurements.get("perimeter_cm"),
                measurements.get("width_cm"),
                measurements.get("height_cm"),
                segmentation_method,
                measurements.get("redness_score"),
                monitoring_status or measurements.get("monitoring_status"),
                1 if is_synthetic else 0,
                orig_path,
                proc_path,
                created_at,
            ),
        )
        conn.commit()
        return int(cursor.lastrowid)


def _rows_to_dicts(cursor: sqlite3.Cursor, rows: List[Tuple[Any, ...]]) -> List[Dict[str, Any]]:
    columns = [col[0] for col in cursor.description]
    return [dict(zip(columns, row)) for row in rows]


def get_all_observations(db_path: Path = DEFAULT_DB_PATH) -> List[Dict[str, Any]]:
    """Fetch all observations ordered newest first."""
    init_db(db_path=db_path)
    with sqlite3.connect(db_path) as conn:
        cursor = conn.execute(
            "SELECT * FROM observations ORDER BY observation_date DESC, id DESC"
        )
        return _rows_to_dicts(cursor, cursor.fetchall())


def get_wound_observations(
    patient_id: str,
    wound_id: str,
    db_path: Path = DEFAULT_DB_PATH,
) -> List[Dict[str, Any]]:
    """Fetch all observations for a specific (patient_id, wound_id) ordered chronologically."""
    init_db(db_path=db_path)
    with sqlite3.connect(db_path) as conn:
        cursor = conn.execute(
            """
            SELECT * FROM observations
            WHERE patient_id = ? AND wound_id = ?
            ORDER BY observation_date ASC, id ASC
            """,
            (patient_id, wound_id),
        )
        return _rows_to_dicts(cursor, cursor.fetchall())


def get_unique_wounds(db_path: Path = DEFAULT_DB_PATH) -> List[Dict[str, Any]]:
    """Return distinct (patient_id, wound_id) pairs with observation counts."""
    init_db(db_path=db_path)
    with sqlite3.connect(db_path) as conn:
        cursor = conn.execute(
            """
            SELECT
                patient_id,
                wound_id,
                MAX(wound_category) AS wound_category,
                COUNT(*) AS obs_count,
                MAX(is_synthetic) AS is_synthetic,
                MIN(observation_date) AS first_date,
                MAX(observation_date) AS latest_date
            FROM observations
            GROUP BY patient_id, wound_id
            ORDER BY latest_date DESC
            """
        )
        return _rows_to_dicts(cursor, cursor.fetchall())


def delete_observation(obs_id: int, db_path: Path = DEFAULT_DB_PATH) -> bool:
    """Delete an observation record and its associated image files."""
    init_db(db_path=db_path)
    with sqlite3.connect(db_path) as conn:
        cursor = conn.execute(
            "SELECT original_image_path, processed_image_path FROM observations WHERE id = ?",
            (obs_id,),
        )
        row = cursor.fetchone()
        if not row:
            return False

        for path_str in row:
            if path_str and os.path.exists(path_str):
                try:
                    os.remove(path_str)
                except OSError:
                    pass

        conn.execute("DELETE FROM observations WHERE id = ?", (obs_id,))
        conn.commit()
        return True


def clear_synthetic_observations(db_path: Path = DEFAULT_DB_PATH) -> int:
    """Remove all synthetic demo observations from the database."""
    init_db(db_path=db_path)
    with sqlite3.connect(db_path) as conn:
        cursor = conn.execute(
            "SELECT id FROM observations WHERE is_synthetic = 1"
        )
        ids = [r[0] for r in cursor.fetchall()]

    deleted = 0
    for obs_id in ids:
        if delete_observation(obs_id, db_path=db_path):
            deleted += 1
    return deleted
