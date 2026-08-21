import logging
import sys
from app.config import settings


def setup_logging():
    """
    Configure application-wide structured logging format.
    """
    log_level = getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO)

    log_format = (
        "[%(asctime)s] [%(levelname)s] [%(name)s:%(lineno)d] - %(message)s"
    )

    logging.basicConfig(
        level=log_level,
        format=log_format,
        handlers=[logging.StreamHandler(sys.stdout)],
    )

    logger = logging.getLogger("modelforge")
    logger.info(f"Logging initialized with level: {settings.LOG_LEVEL}")
    return logger


logger = setup_logging()
