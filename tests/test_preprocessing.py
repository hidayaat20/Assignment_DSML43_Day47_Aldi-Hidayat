"""Unit tests for configuration, data loading fallback, and preprocessing pipeline."""

from __future__ import annotations

import builtins
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import pytest

from src.data.data_loader import load_house_price_data
from src.data.data_preprocessor import build_preprocessor, prepare_train_val_data
from src.utils.config import get_selected_features, load_config


def make_sample_dataframe(n_rows: int = 40, seed: int = 42) -> pd.DataFrame:
    """Create a realistic synthetic Ames Housing DataFrame for deterministic unit tests."""
    rng = np.random.default_rng(seed)
    neighborhoods = ["NAmes", "CollgCr", "OldTown", "Edwards", "Somerst", "NridgHt"]
    qualities = ["Ex", "Gd", "TA", "Fa"]

    overall_qual = rng.integers(3, 10, size=n_rows)
    gr_liv_area = rng.integers(900, 3200, size=n_rows)
    garage_cars = rng.integers(0, 4, size=n_rows)
    total_bsmt_sf = rng.integers(400, 2000, size=n_rows)
    full_bath = rng.integers(1, 4, size=n_rows)
    year_built = rng.integers(1950, 2010, size=n_rows)
    lot_area = rng.integers(4000, 18000, size=n_rows)
    neighborhood = rng.choice(neighborhoods, size=n_rows)
    kitchen_qual = rng.choice(qualities, size=n_rows)
    exter_qual = rng.choice(qualities, size=n_rows)

    sale_price = (
        40000
        + overall_qual * 18000
        + gr_liv_area * 55
        + garage_cars * 12000
        + total_bsmt_sf * 25
        + full_bath * 8000
        + (year_built - 1950) * 500
        + lot_area * 1.5
        + rng.normal(0, 8000, size=n_rows)
    )

    return pd.DataFrame(
        {
            "OverallQual": overall_qual.astype(float),
            "GrLivArea": gr_liv_area.astype(float),
            "GarageCars": garage_cars.astype(float),
            "TotalBsmtSF": total_bsmt_sf.astype(float),
            "FullBath": full_bath.astype(float),
            "YearBuilt": year_built.astype(float),
            "LotArea": lot_area.astype(float),
            "Neighborhood": neighborhood,
            "KitchenQual": kitchen_qual,
            "ExterQual": exter_qual,
            "SalePrice": np.clip(sale_price, 35000, None),
        }
    )


def test_config_loads_relative_paths_and_8_to_10_features() -> None:
    cfg = load_config()
    selected = get_selected_features(cfg)

    assert 8 <= len(selected) <= 10
    assert len(cfg["features"]["numeric"]) > 0
    assert len(cfg["features"]["categorical"]) > 0
    assert not Path(cfg["data"]["local_fallback_path"]).is_absolute()
    assert not Path(cfg["artifacts"]["model_path"]).is_absolute()
    assert not Path(cfg["logging"]["log_file"]).is_absolute()


def test_preprocessor_handles_missing_values_and_unseen_categories() -> None:
    cfg = load_config()
    df = make_sample_dataframe(n_rows=30)
    numeric_features = cfg["features"]["numeric"]
    categorical_features = cfg["features"]["categorical"]
    selected_features = get_selected_features(cfg)

    # Inject missing values into train and test data
    X_train = df[selected_features].iloc[:20].copy()
    X_train.loc[0, "GrLivArea"] = np.nan
    X_train.loc[1, "KitchenQual"] = None

    X_test = df[selected_features].iloc[20:].copy()
    X_test.loc[20, "TotalBsmtSF"] = np.nan
    X_test.loc[21, "Neighborhood"] = "BrandNewUnseenNeighborhood"
    X_test.loc[22, "ExterQual"] = None

    preprocessor = build_preprocessor(numeric_features, categorical_features)
    X_train_transformed = preprocessor.fit_transform(X_train)
    X_test_transformed = preprocessor.transform(X_test)

    assert X_train_transformed.shape[0] == len(X_train)
    assert X_test_transformed.shape[0] == len(X_test)
    assert X_train_transformed.shape[1] == X_test_transformed.shape[1]
    assert not np.isnan(X_train_transformed).any()
    assert not np.isnan(X_test_transformed).any()


def test_prepare_train_val_data_returns_splits_and_reference_stats() -> None:
    cfg = load_config()
    df = make_sample_dataframe(n_rows=50)
    # Add an invalid target row to verify cleanup
    df.loc[0, "SalePrice"] = np.nan

    X_train, X_val, y_train, y_val, ref_stats = prepare_train_val_data(df, cfg)

    assert len(X_train) + len(X_val) == 49
    assert list(X_train.columns) == get_selected_features(cfg)
    assert (y_train > 0).all()
    assert (y_val > 0).all()
    assert set(ref_stats["numeric"].keys()) == set(cfg["features"]["numeric"])
    assert set(ref_stats["categorical"].keys()) == set(cfg["features"]["categorical"])


def test_data_loader_falls_back_to_local_csv_when_kagglehub_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg: Dict[str, Any] = load_config()
    sample_df = make_sample_dataframe(n_rows=15)
    fallback_csv = tmp_path / "train.csv"
    sample_df.to_csv(fallback_csv, index=False)

    # Simulate kagglehub failure by forcing ImportError on kagglehub import
    real_import = builtins.__import__

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "kagglehub":
            raise ImportError("Simulated unavailable kagglehub")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)

    loaded_df = load_house_price_data(config=cfg, fallback_path=fallback_csv, prefer_local=False)
    assert loaded_df.shape == sample_df.shape
    assert "SalePrice" in loaded_df.columns
