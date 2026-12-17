"""Dataset loading utilities using kagglehub with automatic relative-path fallback."""

from __future__ import annotations

import logging
import os
import zipfile
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

from src.utils.config import get_selected_features, load_config, resolve_path
from src.utils.logger import get_logger, log_preprocessing_event


def _find_csv_in_dir(base_dir: Path, filename: str) -> Optional[Path]:
    """Locate target CSV inside a downloaded directory (handling nested dirs or zips)."""
    direct_path = base_dir / filename
    if direct_path.is_file():
        return direct_path

    matches = list(base_dir.rglob(filename))
    if matches:
        return matches[0]

    # Handle case where kagglehub returns an unextracted zip archive
    for zip_path in base_dir.rglob("*.zip"):
        extract_dir = base_dir / "extracted"
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)
        extracted_matches = list(extract_dir.rglob(filename))
        if extracted_matches:
            return extracted_matches[0]

    return None


def validate_dataset_columns(df: pd.DataFrame, config: Dict[str, Any]) -> None:
    """Ensure all configured features and target column exist in the DataFrame."""
    required_cols = set(get_selected_features(config))
    target_col = config["data"]["target_column"]
    required_cols.add(target_col)

    missing = sorted(required_cols - set(df.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")


def load_house_price_data(
    config: Optional[Dict[str, Any]] = None,
    fallback_path: Optional[str | Path] = None,
    prefer_local: Optional[bool] = None,
) -> pd.DataFrame:
    """Load Ames Housing dataset via kagglehub with automatic fallback to data/train.csv.

    Args:
        config: Optional loaded configuration dictionary.
        fallback_path: Optional relative path override for local CSV fallback.
        prefer_local: If True, check local relative fallback first before calling kagglehub.

    Returns:
        Loaded pandas DataFrame containing features and SalePrice target.
    """
    cfg = config or load_config()
    logger = get_logger(
        __name__,
        log_file=cfg.get("logging", {}).get("log_file", "logs/app.log"),
        level=cfg.get("logging", {}).get("level", "INFO"),
    )

    data_cfg = cfg["data"]
    competition = data_cfg.get("kaggle_competition", "house-prices-advanced-regression-techniques")
    train_filename = data_cfg.get("train_filename", "train.csv")
    rel_fallback = fallback_path or data_cfg.get("local_fallback_path", "data/train.csv")
    local_csv_path = resolve_path(rel_fallback)

    if prefer_local is None:
        prefer_local = os.getenv("PREFER_LOCAL_DATA", "false").lower() in {"1", "true", "yes"}

    source_used = ""
    df: Optional[pd.DataFrame] = None

    # Optional local-first shortcut (e.g., offline Docker container)
    if prefer_local and local_csv_path.is_file():
        df = pd.read_csv(local_csv_path)
        source_used = f"local_relative:{rel_fallback}"
    else:
        # Primary loader: kagglehub competition download
        try:
            import kagglehub  # Lazy import so offline/unit-test environments remain lightweight

            log_preprocessing_event(
                logger,
                stage="data_loading_kagglehub_start",
                message="Attempting to download dataset via kagglehub.",
                metadata={"competition": competition},
            )
            downloaded_path = Path(kagglehub.competition_download(competition))
            csv_path = _find_csv_in_dir(downloaded_path, train_filename)
            if csv_path is None:
                raise FileNotFoundError(
                    f"File '{train_filename}' not found inside kagglehub download directory."
                )
            df = pd.read_csv(csv_path)
            source_used = f"kagglehub:{competition}/{train_filename}"
        except Exception as exc:
            log_preprocessing_event(
                logger,
                stage="data_loading_fallback",
                message="kagglehub download unavailable; falling back to local relative path.",
                metadata={
                    "reason": str(exc),
                    "fallback_relative_path": str(rel_fallback),
                },
                level=logging.WARNING,
            )
            if local_csv_path.is_file():
                df = pd.read_csv(local_csv_path)
                source_used = f"local_fallback:{rel_fallback}"
            else:
                raise FileNotFoundError(
                    f"Failed to load dataset from kagglehub ({exc}) and local fallback "
                    f"'{rel_fallback}' does not exist. Place Kaggle's train.csv at "
                    f"'{rel_fallback}' or configure Kaggle API credentials."
                ) from exc

    validate_dataset_columns(df, cfg)

    log_preprocessing_event(
        logger,
        stage="data_loaded",
        message="Successfully loaded house price dataset.",
        metadata={
            "source": source_used,
            "num_rows": int(df.shape[0]),
            "num_columns": int(df.shape[1]),
        },
    )
    return df
