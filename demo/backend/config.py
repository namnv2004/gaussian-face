import os

class Config:
    BASE_DIR = os.path.abspath(os.path.dirname(__file__))
    PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, "../../"))
    DATA_DIR = os.path.join(PROJECT_ROOT, "demo/data")
    SCRIPT_PATH = os.path.join(PROJECT_ROOT, "demo/train_pipeline.sh")
    OUTPUT_BASE = os.path.join(PROJECT_ROOT, "demo/output")

config = Config()
