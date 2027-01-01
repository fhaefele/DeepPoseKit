"""Geometric augmentation settings shared by native and imaug pipelines."""

from dataclasses import dataclass
from math import isfinite


def _finite(value):
    return type(value) in (int, float) and isfinite(value)


@dataclass(frozen=True)
class Augmentation:
    """Sample horizontal flips, then counterclockwise degrees and isotropic zoom."""

    flip_probability: float = 0.0
    rotations: tuple[float, ...] = (0.0,)
    scales: tuple[float, ...] = (1.0,)

    def __post_init__(self):
        if not _finite(self.flip_probability) or not 0 <= self.flip_probability <= 1:
            raise ValueError("flip_probability must be between 0 and 1")
        for name in ("rotations", "scales"):
            values = getattr(self, name)
            if not isinstance(values, (tuple, list)) or not values or not all(map(_finite, values)):
                raise ValueError(f"{name} must be a nonempty sequence of finite numbers")
            object.__setattr__(self, name, tuple(map(float, values)))
        if min(self.scales) <= 0:
            raise ValueError("scales must be positive")

    @property
    def is_identity(self):
        return (
            not self.flip_probability
            and all(angle % 360 == 0 for angle in self.rotations)
            and all(scale == 1 for scale in self.scales)
        )
