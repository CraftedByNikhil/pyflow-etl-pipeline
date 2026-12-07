from __future__ import annotations

from collections.abc import Iterator
import csv
import gzip
import json
from pathlib import Path
import shutil

import pandas as pd

from pyflow.utils import retry
from pyflow.validators import ExtractionError


def stream_csv_rows(file_path: str | Path) -> Iterator[dict[str, str]]:
    path = Path(file_path)
    with open(path, mode="r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            yield row


def read_csv_in_chunks(
    file_path: str | Path, chunk_size: int = 50_000
) -> Iterator[pd.DataFrame]:
    path = Path(file_path)
    if not path.exists():
        raise ExtractionError(f"CSV not found: {path}")
    return pd.read_csv(path, chunksize=chunk_size)


def detect_file_encoding(file_path: str | Path, sample_bytes: int = 65_536) -> str:
    path = Path(file_path)
    if not path.exists():
        raise ExtractionError(f"File not found: {path}")

    raw = path.read_bytes()[:sample_bytes]
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            raw.decode(encoding)
            return encoding
        except UnicodeDecodeError:
            continue
    return "latin-1"


def read_resilient_csv(
    file_path: str | Path, bad_rows_out: str | Path | None = None
) -> pd.DataFrame:
    path = Path(file_path)
    if not path.exists():
        raise ExtractionError(f"CSV not found: {path}")

    encoding = detect_file_encoding(path)
    good_rows: list[list[str]] = []
    bad_rows: list[list[str]] = []

    with open(path, mode="r", encoding=encoding, newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header is None:
            return pd.DataFrame()
        expected_len = len(header)
        good_rows.append(header)

        for row in reader:
            if len(row) == expected_len:
                good_rows.append(row)
            else:
                bad_rows.append(row)

    if bad_rows and bad_rows_out is not None:
        out_path = Path(bad_rows_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, mode="w", encoding="utf-8", newline="") as out_f:
            writer = csv.writer(out_f)
            writer.writerows(bad_rows)

    return pd.DataFrame(good_rows[1:], columns=good_rows[0])


def flatten_nested_json(file_path: str | Path, sep: str = ".") -> pd.DataFrame:
    path = Path(file_path)
    if not path.exists():
        raise ExtractionError(f"JSON file not found: {path}")

    with open(path, mode="r", encoding="utf-8") as f:
        payload = json.load(f)

    if isinstance(payload, dict):
        records = payload.get("data") if isinstance(payload.get("data"), list) else [payload]
    elif isinstance(payload, list):
        records = payload
    else:
        raise ExtractionError("JSON root must be a dict or list of dicts")

    return pd.json_normalize(records, sep=sep)


def merge_excel_sheets(
    file_path: str | Path, sheet_names: list[str] | None = None
) -> pd.DataFrame:
    path = Path(file_path)
    if not path.exists():
        raise ExtractionError(f"Excel file not found: {path}")

    sheets = pd.read_excel(path, sheet_name=sheet_names)
    frames: list[pd.DataFrame] = []
    for sheet_name, df in sheets.items():
        copied = df.copy()
        copied["source_sheet"] = sheet_name
        frames.append(copied)

    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def decompress_gzip_file(source_gz: str | Path, output_path: str | Path) -> Path:
    src = Path(source_gz)
    dst = Path(output_path)
    if not src.exists():
        raise ExtractionError(f"Compressed file not found: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)

    with gzip.open(src, mode="rb") as f_in, open(dst, mode="wb") as f_out:
        shutil.copyfileobj(f_in, f_out)
    return dst


def parquet_to_csv(parquet_path: str | Path, csv_path: str | Path) -> Path:
    src = Path(parquet_path)
    dst = Path(csv_path)
    if not src.exists():
        raise ExtractionError(f"Parquet file not found: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(src)
    df.to_csv(dst, index=False)
    return dst


class Extractor:
    @retry(max_attempts=3, base_delay=0.2)
    def extract(self, file_path: str | Path) -> pd.DataFrame:
        path = Path(file_path)
        if not path.exists():
            raise ExtractionError(f"Source file not found: {path}")
        suffix = path.suffix.lower()
        try:
            if suffix == ".csv":
                return pd.read_csv(path)
            if suffix == ".parquet":
                return pd.read_parquet(path)
            if suffix == ".json":
                return pd.read_json(path)
            if suffix in {".xlsx", ".xls"}:
                return pd.read_excel(path)
        except ExtractionError:
            raise
        except Exception as exc:
            raise ExtractionError(f"Failed to extract '{path}': {exc}") from exc
        raise ExtractionError(f"Unsupported source extension: {suffix}")