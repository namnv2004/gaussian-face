import shutil
import os
import uuid
from typing import List
from fastapi import UploadFile, HTTPException
from demo.backend.config import config

async def process_upload(files: List[UploadFile]) -> dict:
    session_id = str(uuid.uuid4())
    session_dir = os.path.join(config.DATA_DIR, session_id)
    os.makedirs(session_dir, exist_ok=True)

    file_count = 0
    for file in files:
        if not file.filename:
            continue
        
        file_path = os.path.join(session_dir, file.filename)
        
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        file_count += 1

    if file_count == 0:
        if os.path.exists(session_dir):
            shutil.rmtree(session_dir)
        raise HTTPException(status_code=400, detail="No valid files uploaded")

    return {
        "session_id": session_id,
        "message": f"Successfully uploaded {file_count} images",
        "path": session_dir
    }
