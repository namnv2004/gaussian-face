import { useState, useRef } from 'react';
import axios from 'axios';
import { Upload, X, FileUp } from 'lucide-react';
import { API_BASE_URL } from '../config';

export default function UploadStep({ onUploadComplete, compact = false }) {
    const [files, setFiles] = useState([]);
    const [uploading, setUploading] = useState(false);
    const [error, setError] = useState(null);
    const fileInputRef = useRef(null);

    const handleFileChange = (e) => {
        if (e.target.files) {
            const newFiles = Array.from(e.target.files);
            setFiles((prev) => [...prev, ...newFiles]);
        }
    };

    const removeFile = (index) => {
        setFiles((prev) => prev.filter((_, i) => i !== index));
    };

    const handleUpload = async () => {
        if (files.length === 0) return;

        setUploading(true);
        setError(null);

        const formData = new FormData();
        files.forEach((file) => {
            formData.append('files', file);
        });

        try {
            const response = await axios.post(`${API_BASE_URL}/api/upload`, formData, {
                headers: {
                    'Content-Type': 'multipart/form-data',
                },
            });

            if (response.data.session_id) {
                onUploadComplete(response.data.session_id);
            }
        } catch (err) {
            console.error(err);
            setError('Upload failed. Please try again.');
        } finally {
            setUploading(false);
        }
    };

    if (compact) {
        return (
            <div className="space-y-4">
                <div
                    className="border-2 border-dashed border-gray-600 rounded-lg p-4 text-center cursor-pointer hover:border-indigo-500 hover:bg-gray-700/50 transition-all"
                    onClick={() => fileInputRef.current?.click()}
                >
                    <FileUp className="w-8 h-8 mx-auto text-gray-400 mb-2" />
                    <p className="text-gray-300 text-sm">Click to select images</p>
                    <p className="text-xs text-gray-500 mt-1">JPG, PNG</p>
                    <input
                        type="file"
                        multiple
                        ref={fileInputRef}
                        className="hidden"
                        accept="image/*"
                        onChange={handleFileChange}
                    />
                </div>

                {files.length > 0 && (
                    <div className="space-y-3">
                        <div className="flex items-center justify-between">
                            <span className="text-sm text-gray-300">{files.length} images selected</span>
                            <button
                                onClick={() => setFiles([])}
                                className="text-xs text-red-400 hover:text-red-300"
                            >
                                Clear all
                            </button>
                        </div>

                        <div className="max-h-32 overflow-y-auto space-y-1">
                            {files.map((file, idx) => (
                                <div key={idx} className="bg-gray-700 px-2 py-1 rounded text-xs flex items-center justify-between">
                                    <span className="truncate text-gray-300 flex-1" title={file.name}>{file.name}</span>
                                    <button
                                        onClick={() => removeFile(idx)}
                                        className="ml-2 text-gray-500 hover:text-red-400"
                                    >
                                        <X className="w-3 h-3" />
                                    </button>
                                </div>
                            ))}
                        </div>

                        <button
                            onClick={handleUpload}
                            disabled={uploading}
                            className="w-full bg-indigo-600 text-white py-2 rounded-lg hover:bg-indigo-700 disabled:opacity-50 text-sm font-medium transition-colors"
                        >
                            {uploading ? 'Uploading...' : 'Start Training'}
                        </button>
                    </div>
                )}

                {error && (
                    <div className="p-2 bg-red-900/50 border border-red-600 text-red-300 rounded text-xs">
                        {error}
                    </div>
                )}
            </div>
        );
    }

    // Original full-size layout
    return (
        <div className="p-6 bg-white rounded-lg shadow-md max-w-2xl mx-auto">
            <h2 className="text-2xl font-bold mb-4 flex items-center gap-2">
                <Upload className="w-6 h-6" /> Upload Dataset
            </h2>

            <div
                className="border-2 border-dashed border-gray-300 rounded-lg p-8 text-center cursor-pointer hover:bg-gray-50 transition-colors"
                onClick={() => fileInputRef.current?.click()}
            >
                <FileUp className="w-12 h-12 mx-auto text-gray-400 mb-2" />
                <p className="text-gray-600">Click to select images or drag and drop here</p>
                <p className="text-sm text-gray-400 mt-1">(JPG, PNG support)</p>
                <input
                    type="file"
                    multiple
                    ref={fileInputRef}
                    className="hidden"
                    accept="image/*"
                    onChange={handleFileChange}
                />
            </div>

            {files.length > 0 && (
                <div className="mt-4">
                    <h3 className="font-semibold mb-2">Selected Files ({files.length})</h3>
                    <div className="max-h-40 overflow-y-auto grid grid-cols-2 md:grid-cols-3 gap-2">
                        {files.map((file, idx) => (
                            <div key={idx} className="relative bg-gray-100 p-2 rounded text-sm flex items-center justify-between">
                                <span className="truncate flex-1" title={file.name}>{file.name}</span>
                                <button
                                    onClick={() => removeFile(idx)}
                                    className="ml-2 text-red-500 hover:text-red-700"
                                >
                                    <X className="w-4 h-4" />
                                </button>
                            </div>
                        ))}
                    </div>

                    <button
                        onClick={handleUpload}
                        disabled={uploading}
                        className="mt-4 w-full bg-blue-600 text-white py-2 rounded hover:bg-blue-700 disabled:opacity-50 flex justify-center items-center gap-2"
                    >
                        {uploading ? 'Uploading...' : 'Upload & Start Process'}
                    </button>
                </div>
            )}

            {error && (
                <div className="mt-4 p-3 bg-red-100 text-red-700 rounded">
                    {error}
                </div>
            )}
        </div>
    );
}
