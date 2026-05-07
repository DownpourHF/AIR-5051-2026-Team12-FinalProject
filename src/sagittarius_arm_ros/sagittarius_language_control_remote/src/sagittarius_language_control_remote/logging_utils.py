from __future__ import annotations

import json
import logging
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, Optional


def _normalize_level(level_name: Optional[str]) -> int:
    if not level_name:
        return logging.INFO
    return getattr(logging, str(level_name).upper(), logging.INFO)


def _summarize_value(value: Any, max_length: int = 160) -> str:
    if value is None:
        return "null"
    if isinstance(value, (int, float, bool)):
        return repr(value)
    if isinstance(value, str):
        text = value
    else:
        try:
            text = json.dumps(value, ensure_ascii=False, sort_keys=True)
        except Exception:
            text = repr(value)
    if len(text) > max_length:
        return text[: max_length - 3] + "..."
    return text


def format_fields(fields: Dict[str, Any]) -> str:
    parts = []
    for key in sorted(fields.keys()):
        value = fields[key]
        if value is None:
            continue
        parts.append("%s=%s" % (key, _summarize_value(value)))
    return " ".join(parts)


def log_event(logger: logging.Logger, level: int, event: str, **fields: Any) -> None:
    suffix = format_fields(fields)
    if suffix:
        logger.log(level, "%s %s", event, suffix)
    else:
        logger.log(level, "%s", event)


def get_logger(component: str) -> logging.Logger:
    return logging.getLogger("sglc.%s" % component)


def shutdown_logging() -> None:
    root = logging.getLogger()
    for handler in list(root.handlers):
        try:
            handler.flush()
        except Exception:
            pass
        try:
            handler.close()
        except Exception:
            pass
        root.removeHandler(handler)
    logging.shutdown()


def configure_logging(
    component: str,
    cache_dir: Optional[str],
    default_filename: str,
    *,
    level_name: Optional[str] = None,
    log_file: Optional[str] = None,
    enable_stream: bool = True,
) -> Path:
    resolved_level = _normalize_level(level_name or os.environ.get("SGLC_LOG_LEVEL"))
    resolved_file = log_file or os.environ.get("SGLC_LOG_FILE")
    if not resolved_file:
        if not cache_dir:
            raise ValueError("cache_dir is required when log_file is not provided")
        resolved_file = str(Path(cache_dir).expanduser() / default_filename)

    log_path = Path(resolved_file).expanduser().resolve()
    log_path.parent.mkdir(parents=True, exist_ok=True)

    handlers = [logging.FileHandler(log_path, encoding="utf-8")]
    if enable_stream:
        handlers.insert(0, logging.StreamHandler(sys.stderr))

    logging.basicConfig(
        level=resolved_level,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        handlers=handlers,
        force=True,
    )

    logger = get_logger(component)
    log_event(
        logger,
        logging.INFO,
        "logging.configured",
        component=component,
        log_level=logging.getLevelName(resolved_level),
        log_file=str(log_path),
        stream=enable_stream,
    )
    return log_path


@contextmanager
def timed_operation(logger: logging.Logger, event: str, level: int = logging.INFO, **fields: Any) -> Iterator[None]:
    start = time.perf_counter()
    log_event(logger, level, "%s.started" % event, **fields)
    try:
        yield
    except Exception as exc:
        duration_ms = round((time.perf_counter() - start) * 1000, 2)
        log_event(
            logger,
            logging.ERROR,
            "%s.failed" % event,
            duration_ms=duration_ms,
            error=str(exc),
            **fields,
        )
        raise
    else:
        duration_ms = round((time.perf_counter() - start) * 1000, 2)
        log_event(logger, level, "%s.finished" % event, duration_ms=duration_ms, **fields)
