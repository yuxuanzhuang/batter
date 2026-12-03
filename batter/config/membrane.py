"""Options for native AmberTools membrane assembly."""

from __future__ import annotations

import math
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class MembraneBuildConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    lipids: dict[str, float] = Field(default_factory=lambda: {"POPC": 1.0})
    lower_leaflet: dict[str, float] | None = None
    upper_leaflet: dict[str, float] | None = None
    orientation: Literal["input", "ppm", "memembed"] = "input"
    lateral_padding: float = Field(15.0, gt=0.0)
    water_padding: float = Field(15.0, gt=0.0)
    # AmberTools --apl_offset multiplies its starting area per lipid, before NPT.
    area_per_lipid_scale: float = Field(1.0, gt=0.0)
    seed: int = Field(12345, gt=0, le=2147483647)

    @field_validator("lipids", "lower_leaflet", "upper_leaflet")
    @classmethod
    def validate_recipe(cls, recipe):
        if recipe is None:
            return recipe
        if not recipe or any(
            not re.fullmatch(r"[A-Z0-9]{1,4}", species)
            or not math.isfinite(ratio)
            or ratio <= 0
            for species, ratio in recipe.items()
        ):
            raise ValueError("Use Amber lipid names and positive finite mole ratios.")
        return recipe

    @property
    def lipid_names(self) -> list[str]:
        return list(
            dict.fromkeys(
                [
                    *(self.lower_leaflet or self.lipids),
                    *(self.upper_leaflet or self.lipids),
                ]
            )
        )
