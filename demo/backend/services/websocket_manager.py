from fastapi import WebSocket
from typing import List, Dict
import logging

logger = logging.getLogger(__name__)

class ConnectionManager:
    def __init__(self):
        # session_id -> list of websockets
        self.active_connections: Dict[str, List[WebSocket]] = {}

    async def connect(self, websocket: WebSocket, session_id: str):
        await websocket.accept()
        if session_id not in self.active_connections:
            self.active_connections[session_id] = []
        self.active_connections[session_id].append(websocket)
        logger.info(f"Client connected to session {session_id}. Total clients: {len(self.active_connections[session_id])}")

    def disconnect(self, websocket: WebSocket, session_id: str):
        if session_id in self.active_connections:
            if websocket in self.active_connections[session_id]:
                self.active_connections[session_id].remove(websocket)
                logger.info(f"Client disconnected from session {session_id}. Remaining: {len(self.active_connections[session_id])}")
            if not self.active_connections[session_id]:
                del self.active_connections[session_id]

    async def broadcast(self, session_id: str, message: dict):
        if session_id in self.active_connections:
            # Create a copy to iterate safely if we need to remove
            connections = self.active_connections[session_id][:]
            for connection in connections:
                try:
                    await connection.send_json(message)
                except (Exception, RuntimeError) as e:
                    # If socket is closed or error, remove it
                    logger.warning(f"Removing dead connection: {e}")
                    self.disconnect(connection, session_id)
        else:
             # logger.debug(f"No active connections for session {session_id} to broadcast to")
             pass

manager = ConnectionManager()
