"""CPU request split planning for the 910B shape demo."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class SplitPlan:
    batch: int
    source: str
    requested_ratio: float | None
    n0: int = 0
    n1: int = 0

    @property
    def enabled(self) -> bool:
        return self.n0 > 0 and self.n1 > 0

    @property
    def executed_ratio(self) -> float | None:
        return self.n0 / self.batch if self.enabled else None

    def capacity_ranges(self, capacity: int) -> tuple[tuple[int, int], ...]:
        if capacity < self.batch:
            raise ValueError("Device capacity is smaller than the actual batch")
        if not self.enabled:
            return ((0, capacity),)
        return ((0, self.n0), (self.n0, capacity))

    def as_record(self, capacity: int) -> dict:
        return {
            "enabled": self.enabled,
            "ratio_source": self.source,
            "x_requested": self.requested_ratio,
            "x_exec": self.executed_ratio,
            "n0": self.n0,
            "n1": self.n1,
            "N": capacity,
            "capacity_groups": [end - start for start, end in self.capacity_ranges(capacity)],
        }


@dataclass(frozen=True)
class SplitRatio:
    source: str
    value: float | None

    @classmethod
    def parse(cls, value: str) -> "SplitRatio":
        if value == "equal_seed":
            return cls(value, 0.5)
        if value == "unsplit":
            return cls(value, None)
        try:
            ratio = float(value)
        except ValueError as exc:
            raise ValueError("Split ratio must be equal_seed, unsplit or a number in (0, 1)") from exc
        if not math.isfinite(ratio) or not 0 < ratio < 1:
            raise ValueError("Split ratio must be finite and strictly between 0 and 1")
        return cls("configured", ratio)

    def plan(self, batch: int) -> SplitPlan:
        if batch < 0:
            raise ValueError("The actual batch size cannot be negative")
        if batch <= 1 or self.value is None:
            return SplitPlan(batch, self.source, self.value)
        if self.source == "equal_seed":
            n0 = (batch + 1) // 2
        else:
            n0 = max(1, min(batch - 1, round(batch * self.value)))
        return SplitPlan(batch, self.source, self.value, n0, batch - n0)


def parse_batch_ratios(spec: str) -> dict[int, SplitRatio]:
    ratios = {}
    if spec:
        for entry in spec.split(","):
            batch_text, separator, ratio_text = entry.partition(":")
            if not separator or not batch_text.isdecimal():
                raise ValueError("Batch ratios must use batch:ratio entries")
            batch = int(batch_text)
            if batch < 1 or batch in ratios:
                raise ValueError("Batch ratio sizes must be positive and distinct")
            ratios[batch] = SplitRatio.parse(ratio_text)
    return ratios


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=int)
    parser.add_argument("--ratio", default="equal_seed")
    parser.add_argument("--capacity", type=int)
    parser.add_argument("--batch-ratios", default="")
    args = parser.parse_args()
    try:
        default_ratio = SplitRatio.parse(args.ratio)
        overrides = parse_batch_ratios(args.batch_ratios)
        plan = overrides.get(args.batch, default_ratio).plan(args.batch)
        record = plan.as_record(args.batch if args.capacity is None else args.capacity)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(record))
