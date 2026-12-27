from logger.log_record import LogRecord
from torch.utils.tensorboard import SummaryWriter


class TensorBoardLogger:
    def __init__(self, log_dir: str, purge_step: int | None = None):
        self.writer = SummaryWriter(log_dir, purge_step=purge_step)

    def log(self, record: LogRecord):
        prefix = record.split
        if record.evaluation_dataset is not None:
            prefix = f"{prefix}/{record.evaluation_dataset}"
        for k, v in record.metrics.items():
            self.writer.add_scalar(
                f"{prefix}/{k}",
                v,
                record.step,
            )

    def close(self):
        self.writer.close()
