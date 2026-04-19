"""NexusPulse AI - Session Manager Service

Manages file uploads, session state, and DataFrame storage.
Each uploaded file gets a unique session_id; the DataFrame
is kept in memory for fast querying by the Pandas Agent.
"""

import uuid
import pandas as pd
from pathlib import Path
from datetime import datetime
from typing import Optional

from app.core.config import settings


class SessionManager:
    """In-memory session store mapping session_id -> data context."""

    def __init__(self):
        self._sessions: dict[str, dict] = {}
        self._upload_dir = Path(settings.UPLOAD_DIR)
        self._upload_dir.mkdir(parents=True, exist_ok=True)

    # ----------------------------------------------------------
    # Public API
    # ----------------------------------------------------------
    def create_session(self, filename: str, file_bytes: bytes) -> dict:
        """Save uploaded file, parse if CSV, return session metadata."""
        session_id = uuid.uuid4().hex[:12]
        file_type = self._detect_type(filename)

        # Persist raw file
        save_path = self._upload_dir / f"{session_id}_{filename}"
        save_path.write_bytes(file_bytes)

        # Build session context
        session = {
            "session_id": session_id,
            "filename": filename,
            "file_type": file_type,
            "file_path": str(save_path),
            "created_at": datetime.utcnow(),
            "dataframe": None,
            "columns": [],
            "row_count": 0,
        }

        # Parse CSV immediately
        if file_type == "csv":
            df = pd.read_csv(save_path)
            session["dataframe"] = df
            session["columns"] = df.columns.tolist()
            session["row_count"] = len(df)

        self._sessions[session_id] = session
        return session

    def get_session(self, session_id: str) -> Optional[dict]:
        """Retrieve session by ID."""
        return self._sessions.get(session_id)

    def get_dataframe(self, session_id: str) -> Optional[pd.DataFrame]:
        """Get the pandas DataFrame for a session."""
        session = self.get_session(session_id)
        if session and session["dataframe"] is not None:
            return session["dataframe"].copy()
        return None

    def list_sessions(self) -> list[dict]:
        """List all active sessions (without DataFrames)."""
        result = []
        for sid, s in self._sessions.items():
            result.append({
                "session_id": sid,
                "filename": s["filename"],
                "file_type": s["file_type"],
                "created_at": s["created_at"],
                "row_count": s["row_count"],
                "columns": s["columns"],
            })
        return result

    def delete_session(self, session_id: str) -> bool:
        """Remove session and its uploaded file."""
        session = self._sessions.pop(session_id, None)
        if session:
            path = Path(session["file_path"])
            if path.exists():
                path.unlink()
            return True
        return False

    # ----------------------------------------------------------
    # Internal
    # ----------------------------------------------------------
    @staticmethod
    def _detect_type(filename: str) -> str:
        suffix = Path(filename).suffix.lower()
        type_map = {
            ".csv": "csv",
            ".pdf": "pdf",
            ".xlsx": "excel",
            ".xls": "excel",
        }
        return type_map.get(suffix, "unknown")


# Singleton instance
session_manager = SessionManager()
