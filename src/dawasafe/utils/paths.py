"""Central file paths, all relative to the repository root.

Every script imports paths from here so that nothing is hard-coded and the
project runs the same on every team member's laptop.
"""
from pathlib import Path

# src/dawasafe/utils/paths.py -> parents[3] is the repo root
ROOT = Path(__file__).resolve().parents[3]

DATA = ROOT / "data"
RAW = DATA / "raw"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"
GROUND_TRUTH = DATA / "ground_truth"
RESULTS = ROOT / "results"

# Raw inputs (never modified)
AZ_CSV = RAW / "A_Z_medicines_dataset_of_India.csv"
MED250K_CSV = RAW / "medicine_dataset.csv"
IMD_CSV = RAW / "indian_medicine_data_mohneesh7.csv"
ISMP_CONFUSED_PDF = RAW / "ISMP_ConfusedDrugNames_NEW.pdf"
ISMP_HIGH_ALERT_ACUTE_PDF = RAW / "ISMP_HighAlert_AcuteCare_List_NEW.pdf"
GT_XLSX = RAW / "LASA_ground_truth_pairs_new.xlsx"
