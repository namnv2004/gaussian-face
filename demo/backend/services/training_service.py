import asyncio
import os
import glob
import re
import logging
from demo.backend.config import config
from demo.backend.services.websocket_manager import manager

logger = logging.getLogger(__name__)

# Store status in memory
training_status = {}

async def run_training_task(session_id: str, env_name: str, num_cams: int):
    try:
        training_status[session_id] = {"status": "Processing", "logs": [], "progress": 0}
        await manager.broadcast(session_id, training_status[session_id])
        
        dataset_rel_path = f"demo/data/{session_id}"
        
        cmd = [
            "/bin/bash",
            config.SCRIPT_PATH,
            dataset_rel_path,
            env_name,
            str(num_cams)
        ]
        
        logger.info(f"Starting training for {session_id}: {' '.join(cmd)}")
        training_status[session_id]["logs"].append(f"Starting command: {' '.join(cmd)}")
        await manager.broadcast(session_id, training_status[session_id])
        
        # Use asyncio subprocess to avoid blocking the event loop
        process = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            cwd=config.PROJECT_ROOT,
            limit=10 * 1024 * 1024  # 10MB limit
        )
        
        # Custom async line reader
        async def read_until_separator(stream, separators=b'\r\n'):
            buffer = bytearray()
            while True:
                chunk = await stream.read(1)
                if not chunk:
                    if buffer:
                        return buffer.decode('utf-8', errors='replace').strip()
                    return None
                
                char = chunk[0]
                if char in separators:
                    if buffer:
                        return buffer.decode('utf-8', errors='replace').strip()
                    continue
                
                buffer.append(char)
                if len(buffer) > 2000:
                    return buffer.decode('utf-8', errors='replace').strip()

        while True:
            line = await read_until_separator(process.stdout)
            if line is None:
                break
            
            if not line: continue
            
            is_progress_bar = "Training progress:" in line or "it/s]" in line or "%|" in line
            
            if not is_progress_bar:
                training_status[session_id]["logs"].append(line)
            
            _parse_progress(session_id, line)
            
            update_msg = {
                "status": training_status[session_id]["status"],
                "progress": training_status[session_id]["progress"],
                "new_log": line if not is_progress_bar else None
            }
            await manager.broadcast(session_id, update_msg)

        await process.wait()
        
        if process.returncode == 0:
            _handle_success(session_id, dataset_rel_path, env_name)
        else:
            _handle_failure(session_id, f"Code {process.returncode}")

    except Exception as e:
        logger.error(f"Training error: {e}")
        _handle_failure(session_id, str(e))

def _parse_progress(session_id: str, line: str):
    """Parses the log line to update training progress and status."""
    if "PHASE 0" in line:
        training_status[session_id]["progress"] = 10
        training_status[session_id]["status"] = "Phase 0: Data Preparation"
    elif "PHASE 1" in line:
        training_status[session_id]["progress"] = 30
        training_status[session_id]["status"] = "Phase 1: Training"
    elif "PHASE 2 & 3" in line:
        training_status[session_id]["progress"] = 80
        training_status[session_id]["status"] = "Phase 2 & 3: Rendering & Mesh Processing"
    elif "Processing @" in line:
        status_match = re.search(r'Processing @ (\d+)', line)
        if status_match:
            training_status[session_id]["status"] = f"Processing Iteration {status_match.group(1)}"
    elif "PIPELINE COMPLETED" in line:
        training_status[session_id]["progress"] = 100
        training_status[session_id]["status"] = "Completed"
    
    elif "Training progress:" in line or "it/s]" in line or "%|" in line:
        match = re.search(r'(\d+)%', line)
        if match:
            iter_pct = int(match.group(1))
            current_progress = 30 + int(iter_pct * 0.4)
            training_status[session_id]["progress"] = current_progress
            training_status[session_id]["status"] = f"Training: {iter_pct}%"

def _handle_success(session_id: str, dataset_rel_path: str, env_name: str):
    training_status[session_id]["status"] = "Completed"
    training_status[session_id]["progress"] = 100
    
    result_dir = os.path.join(config.OUTPUT_BASE, dataset_rel_path, env_name)
    ply_files = glob.glob(os.path.join(result_dir, "**/*.ply"), recursive=True)
    
    final_ply = None
    iter_15000 = [f for f in ply_files if "15000" in f]
    prioritized = [f for f in iter_15000 if "fuse_post.ply" in f]
    if not prioritized: prioritized = [f for f in iter_15000 if "point_cloud.ply" in f]
    
    if prioritized:
        final_ply = prioritized[-1]
        rel_path = os.path.relpath(final_ply, config.OUTPUT_BASE)
        training_status[session_id]["result_url"] = f"/results/{rel_path}"
        
    asyncio.create_task(manager.broadcast(session_id, training_status[session_id]))

def _handle_failure(session_id: str, error_msg: str):
    training_status[session_id]["status"] = "Failed"
    training_status[session_id]["error"] = error_msg
    asyncio.create_task(manager.broadcast(session_id, training_status[session_id]))

def get_status(session_id: str):
    return training_status.get(session_id)
