from __future__ import annotations

from collections import Counter, defaultdict, deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import wraps
import json
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
import sqlite3
import time
from typing import Any, ParamSpec, TypeVar

import pandas as pd
import yaml

from pyflow.validators import ConfigError

P = ParamSpec("P")
R = TypeVar("R")
F = TypeVar("F", bound=Callable[..., Any])


def load_config(path: str | Path) -> dict[str, Any]:
    file_path = Path(path)
    if not file_path.exists():
        raise ConfigError(f"config file not found: {path}")

    if not file_path.is_file():
        raise ConfigError(f"config path is not a file: {path}")

    try:
        if file_path.suffix.lower() == ".json":
            with open(file_path, "r", encoding="utf-8") as json_file:
                data = json.load(json_file)
        elif file_path.suffix.lower() in {".yml", ".yaml"}:
            with open(file_path, "r", encoding="utf-8") as yaml_file:
                data = yaml.safe_load(yaml_file)
        else:
            raise ConfigError(f"unsupported config file format: {path}")
    except (json.JSONDecodeError, yaml.YAMLError) as e:
        raise ConfigError(f"failed to parse config file: {path}: {e}") from e

    if not isinstance(data, dict):
        raise ConfigError(f"config root must be a mapping: {path}")

    return data


def get_logger(
    name: str = "pyflow",
    log_file: str | Path = "logs/pyflow.log",
    level: int = logging.INFO,
    max_bytes: int = 1_000_000,
    backup_count: int = 3,
) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(level)

    if logger.handlers:
        return logger

    path = Path(log_file)
    path.parent.mkdir(parents=True, exist_ok=True)

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )

    file_handler = RotatingFileHandler(
        path,
        maxBytes=max_bytes,
        backupCount=backup_count,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    logger.propagate = False

    return logger


def timer(func: F) -> F:
    @wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        start = time.perf_counter()
        try:
            return func(*args, **kwargs)
        finally:
            elapsed = time.perf_counter() - start
            logger = get_logger()
            logger.info("%s completed in %.4fs", func.__name__, elapsed)

    return wrapper  # type: ignore[return-value]


def retry(
    max_attempts: int = 3,
    base_delay: float = 1.0,
    exceptions: tuple[type[BaseException], ...] = (Exception,),
) -> Callable[[F], F]:
    def decorator(func: F) -> F:
        @wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            logger = get_logger()
            for attempt in range(1, max_attempts + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions as exc:
                    if attempt == max_attempts:
                        logger.error(
                            "%s failed after %d attempts: %s",
                            func.__name__,
                            max_attempts,
                            exc,
                        )
                        raise
                    delay = base_delay * (2 ** (attempt - 1))
                    logger.warning(
                        "%s attempt %d/%d failed (%s); retrying in %.2fs",
                        func.__name__,
                        attempt,
                        max_attempts,
                        exc,
                        delay,
                    )
                    time.sleep(delay)
            raise RuntimeError("Unreachable retry loop state")

        return wrapper  # type: ignore[return-value]

    return decorator


@contextmanager
def sqlite_connection(db_path: str | Path) -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(str(db_path))
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def analyze_trip_collections(
    trips: list[dict[str, Any]], window_size: int = 5
) -> dict[str, Any]:
    pickup_counts: Counter[str] = Counter()
    hourly_fares: defaultdict[int, list[float]] = defaultdict(list)
    recent_window: deque[str] = deque(maxlen=window_size)

    for trip in trips:
        pickup = str(trip.get("pickup_zone", "unknown"))
        hour = int(trip.get("pickup_hour", 0))
        fare = float(trip.get("fare_amount", 0.0))
        trip_id = str(trip.get("trip_id", ""))

        pickup_counts[pickup] += 1
        hourly_fares[hour].append(fare)
        if trip_id:
            recent_window.append(trip_id)

    avg_fare_by_hour = {
        hour: round(sum(fares) / len(fares), 2)
        for hour, fares in sorted(hourly_fares.items())
        if fares
    }

    return {
        "pickup_location_counts": dict(pickup_counts.most_common()),
        "hourly_fare_averages": avg_fare_by_hour,
        "rolling_trip_ids": list(recent_window),
    }


def benchmark_list_vs_set_lookup(size: int = 100_000, lookups: int = 1_000) -> dict[str, float]:
    items = [f"item_{i}" for i in range(size)]
    item_set = set(items)
    targets = [f"item_{i}" for i in range(0, size, max(1, size // lookups))]

    t0 = time.perf_counter()
    list_hits = sum(1 for target in targets if target in items)
    list_elapsed = time.perf_counter() - t0

    t1 = time.perf_counter()
    set_hits = sum(1 for target in targets if target in item_set)
    set_elapsed = time.perf_counter() - t1

    assert list_hits == set_hits
    return {
        "list_lookup_sec": round(list_elapsed, 6),
        "set_lookup_sec": round(set_elapsed, 6),
    }


@dataclass(frozen=True)
class TripRecord:
    trip_id: str
    pickup_datetime: str
    dropoff_datetime: str
    pickup_location_id: int
    dropoff_location_id: int
    fare_amount: float


def deduplicate_trip_records(records: list[TripRecord]) -> list[TripRecord]:
    seen: set[TripRecord] = set()
    unique_records: list[TripRecord] = []
    for record in records:
        if record not in seen:
            seen.add(record)
            unique_records.append(record)
    return unique_records


def poll_directory_once(
    watch_dir: str | Path, known_mtimes: dict[str, float], pattern: str = "*"
) -> list[Path]:
    folder = Path(watch_dir)
    folder.mkdir(parents=True, exist_ok=True)
    detected: list[Path] = []

    for file_path in sorted(folder.glob(pattern)):
        if not file_path.is_file():
            continue
        key = str(file_path.resolve())
        mtime = file_path.stat().st_mtime
        if key not in known_mtimes or known_mtimes[key] != mtime:
            known_mtimes[key] = mtime
            detected.append(file_path)

    return detected


@dataclass
class DatasetPipelineConfig:
    name: str
    source_path: str
    table_name: str
    db_path: str = "pyflow_warehouse.db"
    required_columns: list[str] = field(default_factory=list)
    non_null_columns: list[str] = field(default_factory=list)
    positive_columns: list[str] = field(default_factory=list)
    numeric_ranges: dict[str, tuple[float, float]] = field(default_factory=dict)
    datetime_col: str | None = None
    group_col: str | None = None
    value_col: str | None = None
    query_filter: str | None = None
    dedup_subset: list[str] | None = None
    outlier_cols: list[str] = field(default_factory=list)
    fill_strategies: dict[str, Any] = field(default_factory=dict)


def debug_transform_step(df: pd.DataFrame, cfg: DatasetPipelineConfig) -> pd.DataFrame:
    from pyflow.transformers import Transformer

    return Transformer().transform(df, cfg)