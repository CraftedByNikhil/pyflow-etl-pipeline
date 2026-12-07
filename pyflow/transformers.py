from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from pyflow.utils import DatasetPipelineConfig, timer
from pyflow.validators import TransformationError


def analyze_email_domains(emails: list[str]) -> dict[str, int]:
    cleaned_domains = [
        email.strip().lower().split("@", 1)[1]
        for email in emails
        if "@" in email and email.strip().split("@", 1)[1]
    ]
    return {domain: cleaned_domains.count(domain) for domain in sorted(set(cleaned_domains))}


def load_csv_optimized(
    file_path: str | Path,
    dtype_map: dict[str, str] | None = None,
    usecols: Sequence[str] | None = None,
    category_threshold: float = 0.5,
) -> pd.DataFrame:
    path = Path(file_path)
    if not path.exists():
        raise TransformationError(f"CSV file not found: {path}")

    df = pd.read_csv(path, dtype=dtype_map, usecols=usecols, low_memory=False)
    row_count = len(df)
    if row_count == 0:
        return df

    for col in df.select_dtypes(include=["object", "string"]).columns:
        unique_ratio = df[col].nunique(dropna=True) / row_count
        if unique_ratio <= category_threshold:
            df[col] = df[col].astype("category")

    for col in df.select_dtypes(include=["int64"]).columns:
        df[col] = pd.to_numeric(df[col], downcast="integer")

    for col in df.select_dtypes(include=["float64"]).columns:
        df[col] = pd.to_numeric(df[col], downcast="float")

    return df


def handle_missing_values(
    df: pd.DataFrame,
    drop_if_missing: Sequence[str] | None = None,
    fill_strategies: dict[str, Any] | None = None,
) -> pd.DataFrame:
    out = df.copy()
    if drop_if_missing:
        existing_drop_cols = [c for c in drop_if_missing if c in out.columns]
        if existing_drop_cols:
            out = out.dropna(subset=existing_drop_cols)

    if fill_strategies:
        for col, strategy in fill_strategies.items():
            if col not in out.columns:
                continue
            if strategy == "mean" and pd.api.types.is_numeric_dtype(out[col]):
                out[col] = out[col].fillna(out[col].mean())
            elif strategy == "median" and pd.api.types.is_numeric_dtype(out[col]):
                out[col] = out[col].fillna(out[col].median())
            elif strategy == "mode":
                mode_vals = out[col].mode(dropna=True)
                if not mode_vals.empty:
                    out[col] = out[col].fillna(mode_vals.iloc[0])
            elif strategy == "ffill":
                out[col] = out[col].ffill()
            else:
                out[col] = out[col].fillna(strategy)

    return out


def remove_outliers_iqr(
    df: pd.DataFrame,
    columns: Sequence[str],
    multiplier: float = 1.5,
) -> pd.DataFrame:
    out = df.copy()
    mask = pd.Series(True, index=out.index)

    for col in columns:
        if col not in out.columns or not pd.api.types.is_numeric_dtype(out[col]):
            continue
        q1 = out[col].quantile(0.25)
        q3 = out[col].quantile(0.75)
        iqr = q3 - q1
        if pd.isna(iqr) or iqr == 0:
            continue
        lower = q1 - multiplier * iqr
        upper = q3 + multiplier * iqr
        col_mask = out[col].between(lower, upper) | out[col].isna()
        mask &= col_mask

    return out.loc[mask].reset_index(drop=True)


def deduplicate_dataframe(
    df: pd.DataFrame,
    subset: Sequence[str] | None = None,
    keep: str = "first",
) -> pd.DataFrame:
    valid_subset = [c for c in subset if c in df.columns] if subset else None
    return df.drop_duplicates(subset=valid_subset, keep=keep).reset_index(drop=True)  # type: ignore[arg-type]


def merge_dataframes(
    frames: Sequence[pd.DataFrame],
    on: str | Sequence[str] | None = None,
    how: str = "inner",
) -> pd.DataFrame:
    if not frames:
        return pd.DataFrame()
    if on is None:
        return pd.concat(list(frames), ignore_index=True)

    merged = frames[0].copy()
    for right_df in frames[1:]:
        merged = pd.merge(merged, right_df, on=on, how=how)  # type: ignore[arg-type]
    return merged


def aggregate_metrics(
    df: pd.DataFrame,
    group_by: str | Sequence[str],
    agg_spec: dict[str, str | list[str]],
) -> pd.DataFrame:
    group_cols = [group_by] if isinstance(group_by, str) else list(group_by)
    missing_groups = [c for c in group_cols if c not in df.columns]
    if missing_groups:
        raise TransformationError(f"Missing group columns: {missing_groups}")

    valid_agg = {col: funcs for col, funcs in agg_spec.items() if col in df.columns}
    if not valid_agg:
        raise TransformationError("No valid aggregation columns found in DataFrame")

    grouped = df.groupby(group_cols, observed=False).agg(valid_agg)
    grouped.columns = [
        f"{col}_{func}" if isinstance(func, str) else f"{col}_{'_'.join(func)}"
        for col, func in grouped.columns
    ]
    return grouped.reset_index()


def enrich_datetime_features(
    df: pd.DataFrame,
    datetime_col: str,
    prefix: str | None = None,
) -> pd.DataFrame:
    out = df.copy()
    if datetime_col not in out.columns:
        raise TransformationError(f"Datetime column '{datetime_col}' not found")

    dt_series = pd.to_datetime(out[datetime_col], errors="coerce")
    col_prefix = prefix or datetime_col
    out[datetime_col] = dt_series
    out[f"{col_prefix}_year"] = dt_series.dt.year
    out[f"{col_prefix}_month"] = dt_series.dt.month
    out[f"{col_prefix}_day"] = dt_series.dt.day
    out[f"{col_prefix}_hour"] = dt_series.dt.hour
    out[f"{col_prefix}_dayofweek"] = dt_series.dt.dayofweek
    return out


def add_rolling_metrics(
    df: pd.DataFrame,
    value_col: str,
    window: int = 7,
    group_col: str | None = None,
    sort_col: str | None = None,
) -> pd.DataFrame:
    out = df.copy()
    if sort_col and sort_col in out.columns:
        out = out.sort_values(sort_col).reset_index(drop=True)

    target_name = f"{value_col}_rolling_{window}"
    if group_col and group_col in out.columns:
        out[target_name] = (
            out.groupby(group_col, observed=False)[value_col]
            .transform(lambda s: s.rolling(window=window, min_periods=1).mean())
        )
    else:
        out[target_name] = out[value_col].rolling(window=window, min_periods=1).mean()

    return out


def filter_with_query(df: pd.DataFrame, expr: str) -> pd.DataFrame:
    if not expr.strip():
        return df.copy()
    return df.query(expr, engine="python").reset_index(drop=True)


class Transformer:
    @timer
    def transform(self, df: pd.DataFrame, cfg: DatasetPipelineConfig) -> pd.DataFrame:
        try:
            out = df.copy()
            if cfg.dedup_subset:
                out = deduplicate_dataframe(out, subset=cfg.dedup_subset)
            if cfg.fill_strategies:
                out = handle_missing_values(out, fill_strategies=cfg.fill_strategies)
            if cfg.datetime_col and cfg.datetime_col in out.columns:
                out = enrich_datetime_features(out, datetime_col=cfg.datetime_col)
            if cfg.outlier_cols:
                out = remove_outliers_iqr(out, columns=cfg.outlier_cols)
            if cfg.query_filter:
                out = filter_with_query(out, cfg.query_filter)
            if cfg.value_col and cfg.value_col in out.columns:
                out = add_rolling_metrics(
                    out,
                    value_col=cfg.value_col,
                    window=3,
                    group_col=cfg.group_col,
                    sort_col=cfg.datetime_col,
                )
            return out
        except TransformationError:
            raise
        except Exception as exc:
            raise TransformationError(f"Transformation failed for '{cfg.name}': {exc}") from exc