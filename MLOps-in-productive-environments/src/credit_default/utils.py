import logging
import sys

from loguru import logger


def setup_logging(log_file: str = "") -> None:
    """Configure loguru logger with console and optional file output."""
    logger.remove()
    logger.add(sys.stdout, level="INFO", format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {message}")
    if log_file:
        logger.add(log_file, level="DEBUG", rotation="10 MB")


class InterceptHandler(logging.Handler):
    """Redirect standard logging to loguru."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            level = logger.level(record.levelname).name
        except ValueError:
            level = record.levelno
        logger.opt(depth=6, exception=record.exc_info).log(level, record.getMessage())
