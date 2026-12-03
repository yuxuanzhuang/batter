"""Policies for optional native receptor preparation."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ResidueState(BaseModel):
    model_config = ConfigDict(extra="forbid")
    chain: str = Field(max_length=1)
    resid: int
    icode: str = Field(default="", max_length=1)
    state: Literal[
        "ASP", "ASH", "GLU", "GLH", "HID", "HIE", "HIP", "LYS", "LYN", "CYS", "CYM"
    ]


class ReceptorPrepConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    chains: list[str] = Field(default_factory=list)
    model: int = Field(default=1, ge=1)
    altloc: Literal["error", "highest_occupancy"] = "error"
    gaps: Literal["error", "split"] = "error"
    repair: Literal["none", "amber"] = "none"
    protonation: Literal["preserve", "propka"] = "preserve"
    ph: float | None = Field(default=None, ge=0, le=14, allow_inf_nan=False)
    histidine_default: Literal["HID", "HIE"] = "HIE"
    overrides: list[ResidueState] = Field(default_factory=list)
    remove_resnames: list[str] = Field(default_factory=list)
    receptor_ff: Literal["protein.ff14SB", "protein.ff19SB"] = "protein.ff14SB"

    @model_validator(mode="after")
    def check_policies(self):
        if (self.ph is not None) != (self.protonation == "propka"):
            raise ValueError(
                "Specify an explicit ph with protonation=propka. The preserve policy uses deposited states."
            )
        if any(len(c) > 1 for c in self.chains) or len(set(self.chains)) != len(
            self.chains
        ):
            raise ValueError(
                "PDB chain selectors must be unique single characters (or an empty blank chain)."
            )
        sites = [(o.chain, o.resid, o.icode) for o in self.overrides]
        if len(sites) != len(set(sites)):
            raise ValueError("Each residue may have only one protonation override.")
        return self
