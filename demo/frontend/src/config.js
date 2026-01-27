const HOSTNAME = window.location.hostname;
const PORT = 9001; // Backend port

export const API_BASE_URL = `http://${HOSTNAME}:${PORT}`;
export const WS_BASE_URL = `ws://${HOSTNAME}:${PORT}`;
