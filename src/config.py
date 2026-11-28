"""
Central configuration for the PulseOne FAANG-Grade Product & Growth Analytics Pipeline.
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
WAREHOUSE_PATH = DATA_DIR / "pulseone_warehouse.db"
SQL_DIR = PROJECT_ROOT / "sql"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

RANDOM_SEED = 42

# Simulation parameters (18 months of platform history: 2025-01-01 to 2026-06-30)
SIMULATION_START = "2025-01-01"
SIMULATION_END = "2026-06-30"
N_USERS = 25000

# Business & Unit Economics Assumptions (for ROI & LTV/CAC modeling)
CAC_BY_CHANNEL = {
    "organic_search": 8.50,
    "referral": 14.00,
    "content_seo": 12.00,
    "paid_search": 42.00,
    "paid_social": 36.50,
    "partner_bundle": 24.00,
}

TIER_PRICING_MONTHLY = {
    "free": 0.0,
    "plus": 14.99,
    "pro": 29.99,
}

GROSS_MARGIN_RATE = 0.78
RETENTION_OFFER_COST = 10.00  # Discount/credit cost of proactive save campaign
RETENTION_OFFER_SAVE_PROB = 0.32  # Estimated save rate among true churners contacted
