# DawaSafe

*A machine learning system for detecting look-alike/sound-alike (LASA) medicine brand names in India.*

EDI project, CSE (AI & ML), Vishwakarma Institute of Technology, Pune. See `CLAUDE.md` for the full project plan.

> Decision support and research only, not medical advice. Always confirm with your doctor or pharmacist.

## Setup

```bash
python -m venv .venv
.venv/Scripts/activate        # Windows; use `source .venv/bin/activate` on Linux/macOS
pip install -r requirements.txt
pip install -e .
```

Raw data is **not** in the repository (licensing). Place these files in `data/raw/`:

| File | Source |
|---|---|
| `A_Z_medicines_dataset_of_India.csv` | Kaggle: A-Z Medicine Dataset of India (Shudhanshu Singh) |
| `medicine_dataset.csv` | Kaggle: 250k Medicines Usage, Side Effects and Substitutes (Shudhanshu Singh) |
| `indian_medicine_data_mohneesh7.csv` | Kaggle: Indian Medicine Data (mohneesh7), file `medicine_data.csv` renamed |
| `ISMP_ConfusedDrugNames_NEW.pdf` | ISMP List of Confused Drug Names |
| `ISMP_HighAlert_AcuteCare_List_NEW.pdf` | ISMP High-Alert Medications in Acute Care Settings |
| `LASA_ground_truth_pairs_new.xlsx` | Team-compiled Indian LASA ground truth |

## Running each phase

| Phase | Command |
|---|---|
| 1. Data preparation | `python scripts/phase1_run_all.py` |

Tests: `pytest`
