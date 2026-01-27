import { useState, useEffect, useRef } from 'react';
import axios from 'axios';
import { Loader2, CheckCircle, XCircle, Eye, Wifi, WifiOff } from 'lucide-react';
import { API_BASE_URL, WS_BASE_URL } from '../config';

export default function TrainingMonitor({ sessionId, onTrainingComplete, onProgress, compact = false }) {
    const [status, setStatus] = useState('Initializing');
    const [progress, setProgress] = useState(0);
    const [logs, setLogs] = useState([]);
    const [error, setError] = useState(null);
    const [resultUrl, setResultUrl] = useState(null);
    const [viserReady, setViserReady] = useState(false);
    const logsEndRef = useRef(null);

    const hasStartedRef = useRef(false);
    const viserCheckIntervalRef = useRef(null);
    const wsRef = useRef(null);

    // Check if Viser server is ready
    const checkViserServer = async () => {
        try {
            const controller = new AbortController();
            const timeoutId = setTimeout(() => controller.abort(), 2000);

            // Check via proxy
            const viserUrl = `${API_BASE_URL}/api/viser/`;

            // Use GET instead of HEAD - Viser WebSocket doesn't support HEAD
            await fetch(viserUrl, {
                method: 'GET',
                mode: 'no-cors',
                signal: controller.signal
            });
            clearTimeout(timeoutId);
            setViserReady(true);

            // Should we stop checking? Maybe keep checking to detect disconnects?
            // For now, let's stop checking once found to save resources
            if (viserCheckIntervalRef.current) {
                clearInterval(viserCheckIntervalRef.current);
            }
        } catch (err) {
            setViserReady(false);
        }
    };

    const connectWebSocket = () => {
        if (wsRef.current) return;

        const wsUrl = `${WS_BASE_URL}/api/train/ws/${sessionId}`;

        console.log(`Connecting to WebSocket: ${wsUrl}`);
        const ws = new WebSocket(wsUrl);
        wsRef.current = ws;

        ws.onopen = () => {
            console.log("WebSocket connected");
        };

        ws.onmessage = (event) => {
            try {
                const data = JSON.parse(event.data);

                if (data.status) setStatus(data.status);
                if (data.progress !== undefined) setProgress(data.progress);

                // Handle new log line event vs full logs
                if (data.new_log) {
                    setLogs(prev => [...prev.slice(-99), data.new_log]);
                } else if (data.logs) {
                    // Initial sync or full update
                    setLogs(data.logs);
                }

                if (onProgress) onProgress(data.status, data.progress);

                if (data.status === 'Completed') {
                    setResultUrl(data.result_url);
                    setViserReady(false);
                    if (viserCheckIntervalRef.current) clearInterval(viserCheckIntervalRef.current);
                } else if (data.status === 'Failed') {
                    setError(data.error || 'Training failed');
                    setViserReady(false);
                    if (viserCheckIntervalRef.current) clearInterval(viserCheckIntervalRef.current);
                }
            } catch (err) {
                console.error("Error parsing WS message:", err);
            }
        };

        ws.onclose = () => {
            console.log("WebSocket disconnected. Reconnecting in 2s...");
            wsRef.current = null;
            // Simple auto-reconnect if not finished
            if (status !== 'Completed' && status !== 'Failed') {
                setTimeout(connectWebSocket, 2000);
            }
        };

        ws.onerror = (err) => {
            console.error("WebSocket error:", err);
            ws.close();
        };
    };

    useEffect(() => {
        const startTraining = async () => {
            if (hasStartedRef.current) return;
            hasStartedRef.current = true;

            // Connect WS immediately to catch early logs
            connectWebSocket();

            try {
                const apiUrl = `${API_BASE_URL}/api/train/${sessionId}`;

                // Trigger start
                await axios.post(apiUrl, {
                    session_id: sessionId
                });
            } catch (err) {
                console.error("Failed to start training or already running", err);
            }

            viserCheckIntervalRef.current = setInterval(checkViserServer, 3000);
            checkViserServer();
        };

        startTraining();

        return () => {
            if (viserCheckIntervalRef.current) {
                clearInterval(viserCheckIntervalRef.current);
            }
            if (wsRef.current) {
                wsRef.current.close();
            }
        };
    }, [sessionId]);


    // Auto-scroll logs
    useEffect(() => {
        logsEndRef.current?.scrollIntoView({ behavior: 'smooth' });
    }, [logs]);

    if (compact) {
        return (
            <div className="space-y-3 h-full flex flex-col">
                {/* Status Header */}
                <div className="flex items-center gap-2">
                    {status === 'Completed' ? (
                        <CheckCircle className="w-5 h-5 text-green-400" />
                    ) : status === 'Failed' ? (
                        <XCircle className="w-5 h-5 text-red-400" />
                    ) : (
                        <Loader2 className="w-5 h-5 text-indigo-400 animate-spin" />
                    )}
                    <span className="text-gray-200 font-medium text-sm">{status}</span>
                </div>

                {/* Progress Bar */}
                <div className="w-full bg-gray-700 rounded-full h-2">
                    <div
                        className="bg-indigo-500 h-2 rounded-full transition-all duration-500"
                        style={{ width: `${progress}%` }}
                    />
                </div>
                <p className="text-xs text-gray-500">{progress}% complete</p>

                {/* Viser Status */}
                {status !== 'Completed' && status !== 'Failed' && (
                    <div className="flex items-center gap-2 text-xs">
                        {viserReady ? (
                            <>
                                <Wifi className="w-3 h-3 text-green-400" />
                                <span className="text-green-400">Viewer ready</span>
                            </>
                        ) : (
                            <>
                                <WifiOff className="w-3 h-3 text-yellow-400 animate-pulse" />
                                <span className="text-yellow-400">Waiting for Phase 1...</span>
                            </>
                        )}
                    </div>
                )}

                {/* Logs Panel Removed as per request */}


                {error && (
                    <div className="p-2 bg-red-900/50 border border-red-600 text-red-300 rounded text-xs">
                        {error}
                    </div>
                )}

                {/* Manual Advance Button */}
                {status === 'Completed' && resultUrl && (
                    <button
                        onClick={() => onTrainingComplete(resultUrl)}
                        className="w-full bg-green-600 text-white py-3 rounded-lg hover:bg-green-700 font-bold flex items-center justify-center gap-2"
                    >
                        View Final 3D Model
                    </button>
                )}
            </div>
        );
    }

    return null;
}
