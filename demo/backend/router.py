from fastapi import APIRouter, UploadFile, File, BackgroundTasks, HTTPException, WebSocket, WebSocketDisconnect, Request
from pydantic import BaseModel
from typing import List
import os
import asyncio
import logging

from demo.backend.config import config
from demo.backend.services.websocket_manager import manager
from demo.backend.services.training_service import run_training_task, get_status
from demo.backend.services.upload_service import process_upload
from demo.backend.services.proxy_service import proxy_viser

logger = logging.getLogger(__name__)

router = APIRouter()

# --- Upload Endpoints ---
@router.post("/upload", tags=["upload"])
async def upload_images(files: List[UploadFile] = File(...)):
    return await process_upload(files)

# --- Training Endpoints ---
class TrainRequest(BaseModel):
    session_id: str
    env_name: str = "custom_env"
    num_cams: int = 0

@router.post("/train/{session_id}", tags=["train"])
async def start_training(session_id: str, background_tasks: BackgroundTasks, request: TrainRequest = None):
    # Check if already running
    current_status = get_status(session_id)
    if current_status and current_status.get("status") == "Processing":
        return {"message": "Training already in progress"}

    # Check session
    if not os.path.exists(os.path.join(config.DATA_DIR, session_id)):
        raise HTTPException(status_code=404, detail="Session not found")
        
    env_name = request.env_name if request else "custom_env"
    num_cams = request.num_cams if request else 0
    
    # Use asyncio.create_task for proper async execution with WebSocket broadcasting
    asyncio.create_task(run_training_task(session_id, env_name, num_cams))
    
    return {"message": "Training started", "session_id": session_id}

@router.websocket("/train/ws/{session_id}")
async def websocket_endpoint(websocket: WebSocket, session_id: str):
    await manager.connect(websocket, session_id)
    try:
        # Send current status immediately upon connection
        status = get_status(session_id)
        if status:
            await websocket.send_json(status)
        else:
            await websocket.send_json({"status": "Idle", "progress": 0, "logs": []})
            
        while True:
            # Keep connection alive
            await websocket.receive_text()
    except WebSocketDisconnect:
        manager.disconnect(websocket, session_id)

# --- Viser Proxy Endpoints ---
@router.api_route("/viser/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "OPTIONS", "HEAD", "PATCH"], tags=["viser"])
async def proxy_viser_endpoint(request: Request, path: str = ""):
    return await proxy_viser(request, path)
