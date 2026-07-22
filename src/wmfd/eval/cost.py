"""Cost bookkeeping so accuracy is never reported without its price.

Cost is expressed in multiples of a single world-model forward pass, which is
the dominant term for every detector under consideration.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class CostBudget:
    """Inference cost of a detector, relative to one world-model forward pass."""

    name: str
    relative_cost: float

    def __post_init__(self) -> None:
        if self.relative_cost <= 0:
            raise ValueError(f"relative_cost must be positive, got {self.relative_cost}")


def matched_sample_count(expensive: CostBudget, cheap: CostBudget) -> int:
    """How many samples of `cheap` fit in one sample of `expensive`.

    Returns at least 1 — a baseline always gets one sample even when it is the
    dearer of the pair.
    """
    return max(1, int(expensive.relative_cost // cheap.relative_cost))
