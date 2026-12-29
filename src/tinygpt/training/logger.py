"""Minimal metrics logging: one CSV row per event, plus optional TensorBoard.

CSV (``metrics.csv``) is the source of truth for plots and for docs/EXPERIMENTS.md. TensorBoard
(``torch.utils.tensorboard``, allowed by D-005.4) is used only if it is installed.
"""

from __future__ import annotations

import csv
from pathlib import Path

FIELDS = [
    "step", "tokens_seen", "loss", "val_loss", "val_bpb", "lr", "grad_norm",
    "tokens_per_sec", "loss_scale", "skipped", "elapsed_s",
]  # fmt: skip
# Extra columns of a mixture-of-experts run: busiest expert's load / ideal, share of dropped tokens.
MOE_FIELDS = ["moe_max_load", "moe_drop"]


def _merge_columns(path: Path, fields: list[str]) -> list[str]:
    """Columns of ``path`` plus new ones in ``fields``; the file is rewritten if it gains some."""
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        old, rows = list(reader.fieldnames or []), list(reader)
    merged = old + [k for k in fields if k not in old]
    if merged != old:
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=merged)
            writer.writeheader()
            writer.writerows(rows)
    return merged


class MetricsLogger:
    def __init__(
        self, run_dir: Path, tensorboard: bool = True, extra_fields: list[str] | None = None
    ) -> None:
        run_dir.mkdir(parents=True, exist_ok=True)
        path = run_dir / "metrics.csv"
        new = not path.exists()
        self._fields = FIELDS + (extra_fields or [])
        if not new:  # a resumed run may bring other validation sets (the 4,096 stage does)
            self._fields = _merge_columns(path, self._fields)
        # Kept open for the run on purpose; append mode so a resumed run continues the same CSV.
        self._file = open(path, "a", newline="", encoding="utf-8")  # noqa: SIM115
        self._writer = csv.DictWriter(self._file, fieldnames=self._fields)
        if new:
            self._writer.writeheader()
        self._tb = None
        if tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter

                self._tb = SummaryWriter(str(run_dir / "tb"))
            except Exception:  # tensorboard not installed: CSV only
                self._tb = None

    def log(self, **row: float) -> None:
        self._writer.writerow({k: row.get(k, "") for k in self._fields})
        self._file.flush()
        if self._tb is not None:
            step = int(row["step"])
            for k, v in row.items():
                if k != "step" and isinstance(v, (int, float)):
                    self._tb.add_scalar(k, v, step)

    def close(self) -> None:
        self._file.close()
        if self._tb is not None:
            self._tb.close()
