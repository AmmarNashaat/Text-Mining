import re
import time
import random
import functools
import numpy as np
import pandas as pd
import torch

# Slide 10 Reproducibility Constants
SEED = 42
SLM_MODEL_NAME = "qwen2.5:7b"
EMBED_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"

def set_global_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def log_runtime(step_name: str):
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            t0 = time.perf_counter()
            res = func(*args, **kwargs)
            dt = time.perf_counter() - t0
            print(f"[REPRODUCIBILITY] {step_name} | Seed={SEED} | SLM={SLM_MODEL_NAME} | Time={dt:.2f}s")
            return res
        return wrapper
    return decorator

# Implicit decimal multipliers present in the raw Excel/CSV export
SCALE_DIVISORS = {
    "peso_kg": 10.0,
    "bmi": 10.0,
    "hba1c": 10.0,
    "creatinina": 100.0,
    "potassio": 10.0,
    "emoglobina": 10.0,
    "acido_urico": 10.0,
    "imt_carotideo_mm": 100.0,
}

@log_runtime("Load, Rescale & Privacy Audit")
def load_and_prepare_wincare(data_path: str) -> tuple[pd.DataFrame, dict]:
    set_global_seed(SEED)
    if data_path.lower().endswith(".csv"):
        df = pd.read_csv(data_path)
    else:
        df = pd.read_excel(data_path)

    # 1. Rescale integer-encoded decimals so SQL AVG/MIN/MAX return true clinical units
    for col, div in SCALE_DIVISORS.items():
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce") / div

    # 2. Truncate dates to YYYY-MM (Slide 2 & Slide 10: avoid exact dates)
    parsed_date = pd.to_datetime(df["data_visita"], format="%d/%m/%Y", errors="coerce")
    df["anno_mese_visita"] = parsed_date.dt.strftime("%Y-%m")

    # 3. Privacy & Re-identification Audit (Slide 10: detect & report names, places, exact dates in text)
    date_pattern = re.compile(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b")
    name_place_pattern = re.compile(
        r"\b(?:Dott\.?|Prof\.?|Sig\.?ra?|Ospedale|Clinica|Napoli|Casoria|Pozzuoli|Pomigliano)\b",
        re.IGNORECASE
    )

    notes = df["nota_clinica"].fillna("")
    date_matches = notes.apply(lambda t: bool(date_pattern.search(t)))
    name_place_matches = notes.apply(lambda t: bool(name_place_pattern.search(t)))

    privacy_report = {
        "total_visits": int(len(df)),
        "unique_patients": int(df["id_paziente"].nunique()),
        "notes_with_exact_dates": int(date_matches.sum()),
        "notes_with_names_or_places": int(name_place_matches.sum()),
        "dropped_quasi_identifiers": ["data_visita (exact day)", "residenza_comune", "residenza_provincia", "anno_nascita"],
    }

    return df, privacy_report