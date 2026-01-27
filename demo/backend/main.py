from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import os

from demo.backend.config import config
from demo.backend.router import router

app = FastAPI()

# Allow CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Output directory is in demo/output
print(f"Serving files from: {config.OUTPUT_BASE}")

# Create output dir if not exists
os.makedirs(config.OUTPUT_BASE, exist_ok=True)

# Mount the output directory to serve .ply/.splat files
app.mount("/results", StaticFiles(directory=config.OUTPUT_BASE), name="results")

# Include Router
app.include_router(router, prefix="/api")

@app.get("/")
def read_root():
    return {"message": "GaussianFace Demo Backend Running"}

