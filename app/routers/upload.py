"""NexusPulse AI - Upload Router

Handles file upload (CSV/PDF) and session management endpoints.
"""

from fastapi import APIRouter, UploadFile, File, HTTPException

from app.models.schemas import UploadResponse, FileInfo, SessionInfo
from app.services.session_manager import session_manager
from app.core.config import settings

router = APIRouter(prefix="/api", tags=["upload"])


@router.post("/upload", response_model=UploadResponse)
async def upload_file(file: UploadFile = File(...)):
    """Upload a CSV or PDF file and create a new analysis session."""

    # Validate file extension
    allowed_extensions = {".csv", ".pdf", ".xlsx", ".xls"}
    filename = file.filename or "unknown"
    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""

    if ext not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: {', '.join(allowed_extensions)}"
        )

    # Read file content
    content = await file.read()

    # Validate file size
    if len(content) > settings.max_upload_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File too large. Maximum size: {settings.MAX_UPLOAD_SIZE_MB}MB"
        )

    # Create session
    session = session_manager.create_session(filename, content)

    return UploadResponse(
        session_id=session["session_id"],
        file_info=FileInfo(
            filename=filename,
            file_type=session["file_type"],
            size_bytes=len(content),
            columns=session["columns"],
            row_count=session["row_count"],
        ),
        message=f"File '{filename}' uploaded successfully. "
                f"{'Parsed ' + str(session['row_count']) + ' rows.' if session['file_type'] == 'csv' else 'Ready for processing.'}"
    )


@router.get("/sessions", response_model=list[SessionInfo])
async def list_sessions():
    """List all active analysis sessions."""
    sessions = session_manager.list_sessions()
    return [SessionInfo(**s) for s in sessions]


@router.get("/sessions/{session_id}", response_model=SessionInfo)
async def get_session(session_id: str):
    """Get details of a specific session."""
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    return SessionInfo(
        session_id=session["session_id"],
        filename=session["filename"],
        file_type=session["file_type"],
        created_at=session["created_at"],
        row_count=session["row_count"],
        columns=session["columns"],
    )


@router.delete("/sessions/{session_id}")
async def delete_session(session_id: str):
    """Delete a session and its uploaded file."""
    success = session_manager.delete_session(session_id)
    if not success:
        raise HTTPException(status_code=404, detail="Session not found")
    return {"message": "Session deleted successfully"}
