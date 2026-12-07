from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from pyflow.utils import retry, sqlite_connection, timer
from pyflow.validators import LoadError


def export_to_formats(
    df: pd.DataFrame,
    output_dir: str | Path,
    base_name: str,
    formats: Sequence[str] = ("csv", "json", "parquet"),
) -> dict[str, Path]:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    exported: dict[str, Path] = {}

    for fmt in formats:
        normalized = fmt.lower().lstrip(".")
        target = out_dir / f"{base_name}.{normalized}"
        if normalized == "csv":
            df.to_csv(target, index=False)
        elif normalized == "json":
            df.to_json(target, orient="records", indent=2, date_format="iso")
        elif normalized == "parquet":
            df.to_parquet(target, index=False)
        elif normalized in {"xlsx", "excel"}:
            xlsx_target = out_dir / f"{base_name}.xlsx"
            df.to_excel(xlsx_target, index=False)
            target = xlsx_target
        else:
            raise LoadError(f"Unsupported export format: {fmt}")
        exported[normalized] = target

    return exported


class SQLiteLoader:
    @timer
    @retry(max_attempts=3, base_delay=0.2)
    def load(
        self,
        df: pd.DataFrame,
        db_path: str | Path,
        table_name: str,
        if_exists: str = "replace",
    ) -> int:
        try:
            with sqlite_connection(db_path) as conn:
                df.to_sql(table_name, conn, if_exists=if_exists, index=False)
            return len(df)
        except LoadError:
            raise
        except Exception as exc:
            raise LoadError(f"Failed to load table '{table_name}' into '{db_path}': {exc}") from exc