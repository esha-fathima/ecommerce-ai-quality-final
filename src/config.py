from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
SAMPLE_APP = ROOT / "sample_app" / "ecommerce"
for p in (DATA_RAW, MODELS, REPORTS):
    p.mkdir(parents=True, exist_ok=True)
