from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from pyflow import (
    DatasetPipelineConfig,
    PyFlowOrchestrator,
    ValidationError,
    load_config,
    validate_before_load,
)


def test_load_config_yaml(tmp_path: Path) -> None:
    cfg_file = tmp_path / "sample.yaml"
    cfg_file.write_text("pipeline:\n  name: demo\n", encoding="utf-8")
    loaded = load_config(cfg_file)
    assert loaded["pipeline"]["name"] == "demo"


def test_end_to_end_pipeline(tmp_path: Path) -> None:
    csv_file = tmp_path / "metrics.csv"
    pd.DataFrame(
        {
            "id": [1, 1, 2, 3],
            "date": ["2026-01-01", "2026-01-01", "2026-01-02", "2026-01-03"],
            "region": ["North", "North", "South", "North"],
            "amount": [100.0, 100.0, 200.0, 150.0],
        }
    ).to_csv(csv_file, index=False)

    cfg = DatasetPipelineConfig(
        name="test_metrics",
        source_path=str(csv_file),
        table_name="metrics",
        db_path=str(tmp_path / "test.db"),
        required_columns=["id", "region", "amount"],
        non_null_columns=["id", "amount"],
        numeric_ranges={"amount": (0.0, 10000.0)},
        datetime_col="date",
        group_col="region",
        value_col="amount",
        dedup_subset=["id"],
    )

    result = PyFlowOrchestrator().run(cfg)
    assert result["raw_rows"] == 4
    assert result["loaded_rows"] == 3


def test_validate_before_load_rejects_out_of_range() -> None:
    df = pd.DataFrame({"amount": [10.0, -5.0]})
    with pytest.raises(ValidationError, match="outside"):
        validate_before_load(df, required_columns=["amount"], numeric_ranges={"amount": (0.0, 100.0)})