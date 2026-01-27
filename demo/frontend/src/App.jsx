
import React, { useState, useEffect } from 'react';
import UploadStep from './components/UploadStep';
import ResultViewer from './components/ResultViewer';
import TrainingMonitor from './components/TrainingMonitor';
import { ExternalLink, Eye, EyeOff } from 'lucide-react';

export default function App() {
    const [sessionId, setSessionId] = useState(null);
    const [isTraining, setIsTraining] = useState(false);
    const [resultUrl, setResultUrl] = useState(null);
    const [trainingStatus, setTrainingStatus] = useState('');
    const [progress, setProgress] = useState(0);
    const [showLiveView, setShowLiveView] = useState(false);

    const handleUploadComplete = (id) => {
        setSessionId(id);
        setIsTraining(true);
        setResultUrl(null);
        setShowLiveView(false);
    };

    const handleTrainingComplete = (url) => {
        setResultUrl(url);
        setIsTraining(false);
        setShowLiveView(false);
    };

    const handleTrainingProgress = (status, prog) => {
        setTrainingStatus(status);
        if (prog) setProgress(prog);
    };

    const reset = () => {
        setSessionId(null);
        setResultUrl(null);
        setIsTraining(false);
        setTrainingStatus('');
        setProgress(0);
        setShowLiveView(false);
    };

    const toggleLiveView = () => {
        setShowLiveView(!showLiveView);
    };

    return (
        <div className="h-screen bg-gray-900 flex overflow-hidden">
            {/* Left Panel - Controls */}
            <div className="w-80 bg-gray-800 border-r border-gray-700 flex flex-col">
                <div className="p-4 border-b border-gray-700">
                    <h1 className="text-xl font-bold text-white">GaussianFace</h1>
                    <p className="text-sm text-gray-400">3D Face Reconstruction</p>
                </div>

                <div className="flex-1 overflow-y-auto p-4">
                    {!isTraining && !resultUrl && (
                        <UploadStep onUploadComplete={handleUploadComplete} compact={true} />
                    )}

                    {isTraining && sessionId && (
                        <TrainingMonitor
                            sessionId={sessionId}
                            onTrainingComplete={handleTrainingComplete}
                            onProgress={handleTrainingProgress}
                            compact={true}
                        />
                    )}

                    {resultUrl && (
                        <div className="space-y-4">
                            <div className="bg-green-900/50 border border-green-600 rounded-lg p-3">
                                <p className="text-green-400 font-medium text-sm">✓ Model Ready</p>
                                <p className="text-green-300/70 text-xs mt-1">15,000 iterations</p>
                            </div>

                            <div className="text-xs text-gray-400">
                                <p className="font-medium mb-1">Controls:</p>
                                <ul className="space-y-1 text-gray-500">
                                    <li>• Left click + drag: Rotate</li>
                                    <li>• Scroll: Zoom</li>
                                    <li>• Right click + drag: Pan</li>
                                </ul>
                            </div>

                            <button
                                onClick={reset}
                                className="w-full bg-indigo-600 text-white py-2 px-4 rounded-lg hover:bg-indigo-700 transition-colors text-sm font-medium"
                            >
                                New Session
                            </button>
                        </div>
                    )}
                </div>

                <div className="p-4 border-t border-gray-700 text-xs text-gray-500 text-center">
                    Powered by 2D Gaussian Splatting
                </div>
            </div>

            {/* Right Panel - Viewer */}
            <div className="flex-1 relative bg-gray-950">

                {/* Training in progress */}
                {isTraining && (
                    <div className="h-full flex flex-col">

                        {/* Live View Iframe */}
                        {showLiveView && (
                            <iframe
                                src={`http://${window.location.hostname}:9002`}
                                className="w-full h-full border-0"
                                title="Live Viser Training"
                            />
                        )}

                        {/* Loading / Progress State (shown if not in live view) */}
                        {!showLiveView && (
                            <div className="flex-1 flex flex-col items-center justify-center text-gray-400">
                                <div className="relative w-32 h-32 mb-6">
                                    <div className="absolute inset-0 border-4 border-indigo-500/30 rounded-full" />
                                    <div
                                        className="absolute inset-0 border-4 border-transparent border-t-indigo-500 rounded-full animate-spin"
                                        style={{ animationDuration: '1.5s' }}
                                    />
                                    <div className="absolute inset-4 bg-gray-800 rounded-full flex items-center justify-center">
                                        <span className="text-2xl font-bold text-indigo-400">{progress}%</span>
                                    </div>
                                </div>
                                <p className="text-xl font-medium text-white mb-2">Training in Progress</p>
                                <p className="text-sm text-gray-500">{trainingStatus || 'Initializing...'}</p>
                            </div>
                        )}

                        {/* Toggle Control Bar */}
                        <div className="absolute bottom-6 left-1/2 transform -translate-x-1/2 z-10">
                            {progress >= 30 ? (
                                <button
                                    onClick={toggleLiveView}
                                    className="flex items-center gap-2 bg-indigo-600 text-white px-6 py-3 rounded-full shadow-lg hover:bg-indigo-700 transition-all transform hover:scale-105"
                                >
                                    {showLiveView ? <EyeOff className="w-5 h-5" /> : <Eye className="w-5 h-5" />}
                                    {showLiveView ? 'Hide Live View' : 'Watch Live Training'}
                                </button>
                            ) : (
                                <div className="bg-gray-800/80 backdrop-blur text-gray-400 px-4 py-2 rounded-full text-sm border border-gray-700">
                                    Live view available at 30%
                                </div>
                            )}
                        </div>
                    </div>
                )}

                {/* Result */}
                {!isTraining && resultUrl && (
                    <ResultViewer modelUrl={resultUrl} />
                )}

                {/* Empty State */}
                {!isTraining && !resultUrl && (
                    <div className="h-full flex flex-col items-center justify-center text-gray-500">
                        <div className="w-24 h-24 mb-6 rounded-2xl bg-gray-800 border border-gray-700 flex items-center justify-center">
                            <svg className="w-12 h-12 text-gray-600" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1} d="M4 16l4.586-4.586a2 2 0 012.828 0L16 16m-2-2l1.586-1.586a2 2 0 012.828 0L20 14m-6-6h.01M6 20h12a2 2 0 002-2V6a2 2 0 00-2-2H6a2 2 0 00-2 2v12a2 2 0 002 2z" />
                            </svg>
                        </div>
                        <p className="text-lg font-medium">Ready to Start</p>
                        <p className="text-sm">Upload a video or images to begin reconstruction</p>
                    </div>
                )}
            </div>
        </div>
    );
}
