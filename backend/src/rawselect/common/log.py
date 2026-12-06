"""UTF-8 console and structured logging. The Windows console defaults to GBK/cp936, which turns
Chinese paths and messages into mojibake unless the streams are reconfigured first."""
from __future__ import annotations

import logging
import sys

_FORMAT = "%(asctime)s %(levelname)s %(service)s %(name)s: %(message)s"


def configure_console_utf8() -> None:
    """Reconfigure stdout/stderr to UTF-8. Streams without reconfigure() (pytest capture,
    redirected wrappers) are left alone."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8", errors="backslashreplace")
        except (ValueError, OSError):
            pass


class _ServiceFilter(logging.Filter):
    def __init__(self, service: str) -> None:
        super().__init__()
        self.service = service

    def filter(self, record: logging.LogRecord) -> bool:
        if not hasattr(record, "service"):
            record.service = self.service
        return True


def setup_logging(level: str = "INFO", service: str = "rawselect") -> logging.Logger:
    """Configure the root logger with one UTF-8 console handler tagged with `service`.
    Idempotent: a repeat call replaces the handler it installed before."""
    configure_console_utf8()
    root = logging.getLogger()
    for h in list(root.handlers):
        if getattr(h, "_rawselect", False):
            root.removeHandler(h)
    handler = logging.StreamHandler(sys.stderr)
    handler._rawselect = True  # type: ignore[attr-defined]
    handler.setFormatter(logging.Formatter(_FORMAT))
    handler.addFilter(_ServiceFilter(service))
    root.addHandler(handler)
    root.setLevel(level.upper())
    return logging.getLogger(service)
