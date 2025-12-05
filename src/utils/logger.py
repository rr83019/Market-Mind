import logging
import logging.handlers
import json
import sys
from datetime import datetime


class JsonFormatter(logging.Formatter):
    def format(self, record):
        # Build base log structure
        log_record = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "level": record.levelname,
            "message": record.getMessage(),
            "logger": record.name,
        }

        # Add any extra context passed via 'extra'
        if hasattr(record, "context") and isinstance(record.context, dict):
            log_record.update(record.context)

        return json.dumps(log_record)


class StdoutFormatter(logging.Formatter):
    def format(self, record):
        base = f"[{datetime.utcnow().isoformat()}] [{record.levelname}] {record.getMessage()}"
        if hasattr(record, "context") and isinstance(record.context, dict):
            base += f" | context: {record.context}"
        return base


class Logger:
    def __init__(self, name="MMLogger", log_file="logs/app.log.jsonl", max_bytes=5_000_000, backup_count=5):
        self.logger = logging.getLogger(name)
        self.logger.setLevel(logging.DEBUG)
        self.logger.propagate = False  # Avoid duplicate logs

        if not self.logger.handlers:
            # Stdout handler
            stdout_handler = logging.StreamHandler(sys.stdout)
            stdout_handler.setFormatter(StdoutFormatter())
            self.logger.addHandler(stdout_handler)

            # Rotating file handler for JSONL
            file_handler = logging.handlers.RotatingFileHandler(
                log_file, maxBytes=max_bytes, backupCount=backup_count, encoding="utf-8"
            )
            file_handler.setFormatter(JsonFormatter())
            self.logger.addHandler(file_handler)

    def get_logger(self):
        return self.logger
