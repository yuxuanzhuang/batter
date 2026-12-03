"""Validate executed same-box relative free-energy endpoint masks."""

from functools import lru_cache
import json
from pathlib import Path

from batter._internal.parmed_compat import import_parmed
from batter.utils.amber_controls import amber_positional_controls


def validate_sampled_x_masks(mdout: Path) -> bool:
    """Return False for missing evidence, raise for a proven endpoint mismatch."""
    window = mdout.parent
    scaffold = window.parent / "x-1"
    mapping = scaffold / "scmask.json"
    if not mapping.is_file():
        mapping = window / "scmask.json"
    topology = next(
        (folder / name for folder in (window, scaffold)
         for name in ("vac.prmtop", "full_merged.prmtop", "vac.pdb")
         if (folder / name).is_file()), None,
    )
    if topology is None or not mapping.is_file():
        return False
    controls = amber_positional_controls(mdout)
    masks = tuple(controls.get(key) for key in ("timask1", "timask2", "scmask1", "scmask2"))
    if not any(mask is not None for mask in masks):
        return False
    try:
        return _compare_x_masks(
            topology.resolve(), topology.stat().st_mtime_ns, mapping.resolve(),
            mapping.stat().st_mtime_ns, masks,
        )
    except ValueError as exc:
        raise ValueError(f"Incompatible sampled RBFE masks in {mdout}: {exc}") from exc


@lru_cache(maxsize=128)
def _compare_x_masks(topology, topology_mtime, mapping, mapping_mtime, masks):
    pmd = import_parmed()
    structure = pmd.load_file(str(topology))
    roles = json.loads(mapping.read_text())
    verified = True
    conventions = {"separate", "common"}
    for i, (timask, scmask) in enumerate(zip(masks[:2], masks[2:]), 1):
        all_key = f"scmk{i}_all_indices"
        if all_key not in roles:
            return False
        expected = set(roles[all_key])
        if timask is not None:
            ti = {j + 1 for j in pmd.amber.AmberMask(structure, timask).Selected()}
            if ti != expected:
                raise ValueError(f"endpoint {i} TI region includes the wrong molecules.")
        if scmask is not None:
            sc = {j + 1 for j in pmd.amber.AmberMask(structure, scmask).Selected()} if scmask else set()
            if sc != expected:
                conventions.discard("separate")
            common = set(roles.get(f"scmk{i}_cc_site_indices", ())) | set(roles.get(f"scmk{i}_cc_solvent_indices", ()))
            if sc != expected - common:
                conventions.discard("common")
        if not expected or not conventions:
            raise ValueError(
                f"endpoint {i} soft-core region disagrees with the mapped ligand copies. "
                "Rebuild the affected windows and collect new samples."
            )
        verified &= timask is not None and scmask is not None
    return verified
