"""Identify the restraint convention of prepared and executed traditional DD solvent legs."""

import re
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path

from batter.utils.amber_controls import (
    amber_control_header,
    amber_positional_controls,
    legacy_seed_has_preparation_restraints,
)


def _solvent_ligand_atoms(window: Path, timasks: tuple[str, ...]) -> tuple[str, set[int]]:
    """Resolve the alchemical ligand copy/copies in BATTER's prepared coordinates."""
    ligand_ids = {mask[1:] for mask in timasks if re.fullmatch(r":\d+", mask)}
    if not ligand_ids:
        return "", set()
    comp = window.parent.name
    scaffold = window.parent / f"{comp}-1"
    for folder in (window, scaffold):
        for name in ("vac.pdb", "full.pdb"):
            pdb = folder / name
            if not pdb.is_file():
                continue
            names = set()
            atoms = set()
            found = set()
            with pdb.open() as stream:
                index = 0
                for line in stream:
                    if line.startswith(("ATOM  ", "HETATM")):
                        index += 1
                        resid = line[22:26].strip()
                        if resid in ligand_ids:
                            found.add(resid)
                            names.add(line[17:21].strip())
                            atoms.add(index)
            if len(names) == 1 and found == ligand_ids:
                return names.pop(), atoms
    return "", set()


def _restraint_identity(
    path: Path,
    controls: dict[str, str],
    ligand_atoms: Callable[[tuple[str, ...]], tuple[str, set[int]]],
) -> str:
    if controls["ntr"] == "0":
        return "none"
    weight = controls.get("restraint_wt")
    if weight is not None and float(weight.lower().replace("d", "e")) != 50.0:
        raise ValueError(f"DD solvent restraint weight {weight!r} differs from 50 in {path}.")
    mask = controls.get("restraintmask", "")
    ligand, expected = ligand_atoms(tuple(controls.get(k, "") for k in ("timask1", "timask2")))
    if mask:
        if not re.fullmatch(r":\w+", mask) or (ligand and mask != f":{ligand}"):
            raise ValueError(f"Non-legacy DD solvent restraint mask {mask!r} in {path}.")
        if ligand and weight:
            return "legacy_all_atoms"
    else:
        header = amber_control_header(path)
        group = re.search(
            r"(?im)^\s*Converted from restraintmask[ \t]*\n\s*([^\s]+)\s*\n"
            r"((?:[ \t]*ATOM[ \t]+[0-9 \t]+\n)+)\s*END\s*\n\s*END\b",
            header,
        )
        if group:
            if float(group[1].lower().replace("d", "e")) != 50.0:
                raise ValueError(f"Non-legacy DD solvent GROUP weight in {path}.")
            intervals = []
            for line in group[2].splitlines():
                bounds = [int(i) for i in line.split()[1:]]
                if len(bounds) % 2:
                    raise ValueError(f"Invalid DD solvent GROUP atom ranges in {path}.")
                intervals.extend(zip(bounds[::2], bounds[1::2]))
            if expected:
                ordered = sorted(expected)
                ranges = []
                for index in ordered:
                    if ranges and ranges[-1][1] + 1 == index:
                        ranges[-1] = (ranges[-1][0], index)
                    else:
                        ranges.append((index, index))
                if intervals != ranges:
                    raise ValueError(f"Non-legacy DD solvent GROUP atoms in {path}.")
                return "legacy_all_atoms"
        elif "Converted from restraintmask" in header or re.search(r"(?im)^\s*ATOM\s+\d", header):
            raise ValueError(f"Unrecognized DD solvent GROUP records in {path}.")
    # Active NTR alone cannot identify the actual atoms or spring constant.
    return "position_restrained"


def dd_solvent_window_evidence(window: Path) -> dict[str, Path]:
    """Read production controls; ordinary setup and seed inputs are independent."""
    evidence = {}
    @lru_cache(maxsize=None)
    def ligand_atoms(masks: tuple[str, ...]) -> tuple[str, set[int]]:
        return _solvent_ligand_atoms(window, masks)

    has_production = False
    for path in window.iterdir():
        numbered = re.fullmatch(r"md(in)?-(\d+)(\.out|\.nc|\.rst7)?", path.name)
        if numbered:
            _, index, suffix = numbered.groups()
            if suffix in {".rst7", ".nc"}:
                has_production = True
                continue
            # An old mdin-00 with irest=0 initializes velocities; later
            # chunks are the continuation inputs. Modern md-00 is production.
            historical_seed = path.name.startswith("mdin-") and int(index) == 0
        elif path.name in {
            "mdin-template", "mdin-batch-template", "mdin-remd-template",
            "mdin-current", "mdin-remd-current",
        }:
            historical_seed = False
        else:
            has_production |= path.name in {"FINISHED", "production-start.ps"}
            continue
        controls = amber_positional_controls(path)
        if historical_seed and controls.get("irest") == "0":
            if path.suffix == ".out" and legacy_seed_has_preparation_restraints(window):
                continue
            if not path.suffix and (window / "mdin-01").is_file():
                later = amber_positional_controls(window / "mdin-01")
                mask = controls.get("restraintmask")
                if later.get("irest") == "1" and controls.get("ntr") == "1" and mask:
                    if later.get("ntr") == "0" or (
                        "restraintmask" in later and later["restraintmask"] != mask
                    ):
                        continue
        switch = controls.get("ntr")
        if switch not in {"0", "1"}:
            if path.suffix == ".out" and not controls:
                # A scheduler or engine can fail before it emits the header.
                continue
            raise ValueError(f"Cannot identify the production restraint in {path}.")
        mode = _restraint_identity(path, controls, ligand_atoms)
        evidence.setdefault(mode, path)
    if not evidence and has_production:
        evidence["unknown"] = window
    return evidence


def require_dd_solvent_mode(evidence: dict[str, Path], requested: str | None) -> str | None:
    """Choose the recorded mode or report incompatible historical evidence."""
    observed = {mode: path for mode, path in evidence.items() if mode != "unknown"}
    if "position_restrained" in observed:
        if "none" in observed:
            raise ValueError(f"Conflicting traditional DD solvent production modes: {observed}.")
        if "legacy_all_atoms" not in observed:
            raise ValueError(
                f"Cannot verify the historical all-ligand restraint in {observed['position_restrained']}. "
                "Restore the prepared inputs and topology before resuming."
            )
        del observed["position_restrained"]
    if len(observed) > 1:
        raise ValueError(f"Conflicting traditional DD solvent production modes: {observed}.")
    if not observed:
        if evidence:
            raise ValueError(f"Missing DD solvent production controls for {evidence['unknown']}.")
        return requested
    mode, source = next(iter(observed.items()))
    if requested is not None and requested != mode:
        raise ValueError(
            f"DD solvent production in {source} uses {mode!r}. Set "
            f"fe_sim.dd_solvent_restraint to {mode!r} to resume, or use a fresh run ID "
            f"for {requested!r}."
        )
    return mode
