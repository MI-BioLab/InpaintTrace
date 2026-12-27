import csv
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Optional, Set

from logger.log_record import LogRecord


class CSVLogger:
    def __init__(
        self,
        path: str | Path,
        splits: Optional[Set[str]] = None,
        evaluation_dataset: Optional[str] = None,
    ):
        """
        Args:
            path (str | Path): Destination CSV file.
            splits (Optional[Set[str]]): Record splits to log, e.g. {"train"} or {"eval"}.
                If None, logs all splits.
            evaluation_dataset: Dataset name for a dedicated evaluation log.
        """
        self.path = Path(path)
        self.splits = splits
        self.evaluation_dataset = evaluation_dataset
        self.row_keys = set()

        self.path.parent.mkdir(parents=True, exist_ok=True)

        # Load the existing schema when appending to a non-empty file.
        has_existing_data = self.path.exists() and self.path.stat().st_size > 0

        self.file = open(self.path, "a", newline="", encoding="utf-8")
        self.writer = None

        if has_existing_data:
            with open(self.path, "r", newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f, delimiter=";")
                self.fieldnames = reader.fieldnames
                self.row_keys = {
                    (row["split"], row["window"], row["epoch"]) for row in reader
                }

            if self.fieldnames:
                self.writer = csv.DictWriter(
                    self.file,
                    fieldnames=self.fieldnames,
                    delimiter=";",
                )
            else:
                self.fieldnames = None
        else:
            self.fieldnames = None

    def log(self, record: LogRecord) -> None:
        if self.splits is not None and record.split not in self.splits:
            return
        if record.evaluation_dataset != self.evaluation_dataset:
            return

        row = {
            "split": record.split,
            "window": record.window,
            "epoch": record.epoch,
            "step": record.step,
        }
        if self.evaluation_dataset is not None:
            row["evaluation_dataset"] = record.evaluation_dataset
            row["evaluation_window"] = record.evaluation_window
        row.update(record.metrics)

        if self.writer is None:
            self.fieldnames = list(row.keys())
            self.writer = csv.DictWriter(
                self.file,
                fieldnames=self.fieldnames,
                delimiter=";",
            )
            self.writer.writeheader()

        key = (
            record.split,
            str(record.window),
            "" if record.epoch is None else str(record.epoch),
        )
        if key in self.row_keys:
            self._replace_row(key, row)
            return

        self.writer.writerow(row)
        self.file.flush()
        self.row_keys.add(key)

    def _replace_row(self, key: tuple[str, str, str], row: dict) -> None:
        """Replace the metrics for an epoch that was run again."""
        self.file.close()
        temporary_path = None
        try:
            with NamedTemporaryFile(
                mode="w",
                newline="",
                encoding="utf-8",
                dir=self.path.parent,
                delete=False,
            ) as output, self.path.open("r", newline="", encoding="utf-8") as previous:
                temporary_path = Path(output.name)
                writer = csv.DictWriter(output, self.fieldnames, delimiter=";")
                writer.writeheader()
                replaced = False
                for existing in csv.DictReader(previous, delimiter=";"):
                    existing_key = (
                        existing["split"],
                        existing["window"],
                        existing["epoch"],
                    )
                    if existing_key != key:
                        writer.writerow(existing)
                    elif not replaced:
                        writer.writerow(row)
                        replaced = True
            temporary_path.replace(self.path)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
            self.file = self.path.open("a", newline="", encoding="utf-8")
            self.writer = csv.DictWriter(self.file, self.fieldnames, delimiter=";")

    def close(self) -> None:
        self.file.close()
