from __future__ import annotations

import logging
import time
from typing import Any

from pyflow.extractors import (
    Extractor,
    decompress_gzip_file,
    detect_file_encoding,
    flatten_nested_json,
    merge_excel_sheets,
    parquet_to_csv,
    read_csv_in_chunks,
    read_resilient_csv,
    stream_csv_rows,
)
from pyflow.loaders import SQLiteLoader, export_to_formats
from pyflow.transformers import (
    Transformer,
    add_rolling_metrics,
    aggregate_metrics,
    analyze_email_domains,
    deduplicate_dataframe,
    enrich_datetime_features,
    filter_with_query,
    handle_missing_values,
    load_csv_optimized,
    merge_dataframes,
    remove_outliers_iqr,
)
from pyflow.utils import (
    DatasetPipelineConfig,
    TripRecord,
    analyze_trip_collections,
    benchmark_list_vs_set_lookup,
    debug_transform_step,
    deduplicate_trip_records,
    get_logger,
    load_config,
    poll_directory_once,
    retry,
    sqlite_connection,
    timer,
)
from pyflow.validators import (
    ConfigError,
    ExtractionError,
    LoadError,
    PyFlowError,
    TransformationError,
    ValidationError,
    validate_before_load,
)


class PyFlowOrchestrator:
    def __init__(self, logger: logging.Logger | None = None) -> None:
        self.logger = logger or get_logger()
        self.extractor = Extractor()
        self.transformer = Transformer()
        self.loader = SQLiteLoader()

    @timer
    def run(self, cfg: DatasetPipelineConfig) -> dict[str, Any]:
        start = time.perf_counter()
        self.logger.info("Starting PyFlow pipeline for '%s'", cfg.name)

        raw_df = self.extractor.extract(cfg.source_path)
        self.logger.info("Extracted %d rows from %s", len(raw_df), cfg.source_path)

        clean_df = self.transformer.transform(raw_df, cfg)
        self.logger.info("Transformed dataset to %d rows", len(clean_df))

        validate_before_load(
            clean_df,
            required_columns=cfg.required_columns,
            non_null_columns=cfg.non_null_columns,
            numeric_ranges=cfg.numeric_ranges or None,
            logger=self.logger,
        )

        loaded_rows = self.loader.load(clean_df, cfg.db_path, cfg.table_name)
        elapsed = round(time.perf_counter() - start, 4)
        self.logger.info("Loaded %d rows into '%s' in %.4fs", loaded_rows, cfg.table_name, elapsed)

        return {
            "pipeline": cfg.name,
            "raw_rows": len(raw_df),
            "loaded_rows": loaded_rows,
            "table": cfg.table_name,
            "elapsed_sec": elapsed,
        }


__all__ = [
    "ConfigError",
    "DatasetPipelineConfig",
    "ExtractionError",
    "Extractor",
    "LoadError",
    "PyFlowError",
    "PyFlowOrchestrator",
    "SQLiteLoader",
    "TransformationError",
    "Transformer",
    "TripRecord",
    "ValidationError",
    "add_rolling_metrics",
    "aggregate_metrics",
    "analyze_email_domains",
    "analyze_trip_collections",
    "benchmark_list_vs_set_lookup",
    "debug_transform_step",
    "decompress_gzip_file",
    "deduplicate_dataframe",
    "deduplicate_trip_records",
    "detect_file_encoding",
    "enrich_datetime_features",
    "export_to_formats",
    "filter_with_query",
    "flatten_nested_json",
    "get_logger",
    "handle_missing_values",
    "load_config",
    "load_csv_optimized",
    "merge_dataframes",
    "merge_excel_sheets",
    "parquet_to_csv",
    "poll_directory_once",
    "read_csv_in_chunks",
    "read_resilient_csv",
    "remove_outliers_iqr",
    "retry",
    "sqlite_connection",
    "stream_csv_rows",
    "timer",
    "validate_before_load",
]