from logger.log_record import LogRecord


class LogManager:
    def __init__(self, loggers: list):
        self.loggers = loggers

    def log(self, record: LogRecord):
        for logger in self.loggers:
            logger.log(record)

    def close(self):
        for logger in self.loggers:
            if hasattr(logger, "close"):
                logger.close()
