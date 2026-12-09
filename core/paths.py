from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
OUTPUT_DIR = ROOT_DIR / "outputs"
MODULE1_OUTPUT_DIR = OUTPUT_DIR / "module_01"
MODULE2_OUTPUT_DIR = OUTPUT_DIR / "module_02"

def ensure_directories():
    for path in (DATA_DIR, OUTPUT_DIR, MODULE1_OUTPUT_DIR, MODULE2_OUTPUT_DIR):
        path.mkdir(parents=True, exist_ok=True)
