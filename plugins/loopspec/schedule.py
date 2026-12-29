import math
from dataclasses import dataclass
from functools import cached_property


@dataclass(frozen=True)
class Schedule:
    stages: int
    first_depth: int
    second_depth: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.stages, int) or self.stages <= 0:
            raise ValueError(f"recurrence R must be a positive integer, got {self.stages}")
        if not isinstance(self.first_depth, int) or not 1 <= self.first_depth < self.stages or self.stages % self.first_depth:
            raise ValueError(f"first_depth d1 must be a positive divisor of R with d1 < R; got d1={self.first_depth}, R={self.stages}")
        if self.second_depth is not None and (
            not isinstance(self.second_depth, int)
            or not self.first_depth < self.second_depth < self.stages
            or self.second_depth % self.first_depth
        ):
            raise ValueError(
                f"second_depth d2 must be a multiple of d1 with d1 < d2 < R; "
                f"got d2={self.second_depth}, d1={self.first_depth}, R={self.stages}"
            )

    @property
    def final_cycles(self) -> int:
        return self.stages // self.first_depth

    @property
    def second_cycles(self) -> int | None:
        return None if self.second_depth is None else self.second_depth // self.first_depth

    @property
    def q1_stage(self) -> int:
        return self.first_depth - 1

    @property
    def q2_stage(self) -> int | None:
        return None if self.second_depth is None else self.second_depth - 1

    @property
    def final_stage(self) -> int:
        return self.stages - 1

    @property
    def endpoint_kinds(self) -> dict[int, str]:
        kinds = {self.q1_stage: "q1"}
        if self.q2_stage is not None:
            kinds[self.q2_stage] = "q2"
        kinds[self.final_stage] = "final"
        return kinds

    @property
    def endpoint_stages(self) -> tuple[int, ...]:
        return tuple(sorted(self.endpoint_kinds))

    @cached_property
    def _births(self) -> list[int]:
        if self.second_cycles is None:
            return [1] * self.final_cycles
        births = [1] * self.second_cycles
        for step in range(self.second_cycles, self.final_cycles):
            births.append(births[step - 1] + births[step - self.second_cycles])
        return births

    @property
    def max_lanes(self) -> int:
        return sum(self._births)

    @property
    def max_pre(self) -> int:
        return self._births[-1]

    @property
    def max_post(self) -> int:
        ages = {0, self.final_cycles - 1} | ({self.second_cycles - 1} if self.second_cycles else set())
        return sum(self._births[self.final_cycles - 1 - age] for age in ages)

    @property
    def window(self) -> int:
        return self.max_lanes

    @property
    def kv_reserve_draft_tokens(self) -> int:
        return max(2, math.ceil(self.window / 2))

    @property
    def path_len(self) -> int:
        return self.final_cycles
