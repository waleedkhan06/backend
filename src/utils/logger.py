import logging
import json
from datetime import datetime
from typing import Dict, Any, Optional


class StructuredLogger:
    """
    A structured logger that outputs logs in JSON format for better analysis.
    """
    def __init__(self, name: str, level: int = logging.INFO):
        self.logger = logging.getLogger(name)
        self.logger.setLevel(level)

        # Avoid adding handlers multiple times
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter('%(message)s')  # JSON will be the message
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)

    def _log(self, level: int, event: str, **kwargs):
        """
        Log a structured message with additional context.
        """
        log_data = {
            "timestamp": datetime.utcnow().isoformat(),
            "level": logging.getLevelName(level),
            "event": event,
            **kwargs
        }
        self.logger.log(level, json.dumps(log_data))

    def info(self, event: str, **kwargs):
        self._log(logging.INFO, event, **kwargs)

    def warning(self, event: str, **kwargs):
        self._log(logging.WARNING, event, **kwargs)

    def error(self, event: str, **kwargs):
        self._log(logging.ERROR, event, **kwargs)

    def debug(self, event: str, **kwargs):
        self._log(logging.DEBUG, event, **kwargs)


# Create a global logger instance
app_logger = StructuredLogger("rag_chatbot")


def get_logger(name: Optional[str] = None) -> StructuredLogger:
    """
    Get a structured logger instance.
    """
    if name:
        return StructuredLogger(name)
    return app_logger