"""Read executed Amber controls from molecular dynamics output headers."""

from __future__ import annotations

from functools import lru_cache
import math
from pathlib import Path
import re


# Preserve quoted Amber masks (which use ! for negation) while stripping
# comments outside strings from the echoed Fortran namelist.
_QUOTED_OR_COMMENT = re.compile(r"""('[^']*'|"[^"]*")|!.*""")
_CONTROL_FIELD = re.compile(
    r"\b(irest|ntr|restraintmask|restraint_wt|timask1|timask2|scmask1|scmask2|crgmask)\s*=\s*"
    r"""(?:'([^']*)'|"([^"]*)"|([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][+-]?\d+)?))""",
    re.IGNORECASE,
)


def amber_control_header(path: Path) -> str:
    """Read the input or bounded mdout header, including any echoed GROUP cards."""
    lines = []
    with path.open(errors="replace") as stream:
        for line_number, line in enumerate(stream):
            if line_number >= 4096 or "ATOMIC COORDINATES AND VELOCITIES" in line:
                break
            if line.startswith("MBAR Energy analysis"):
                break
            lines.append(line)
    return "".join(lines)


def final_amber_minima(mdout: str, *, ti: bool = False) -> list[dict]:
    """Read every final energy and gradient, including both soft-core TI regions."""
    _, marker, final = mdout.rpartition("FINAL RESULTS")
    if not marker:
        raise ValueError("Missing final Amber minimization summary.")
    parts = re.split(r"^\s*\|\s*TI region\s+(\d+)\s*$", final, flags=re.MULTILINE)
    labels = parts[1::2]
    if (labels or ti) and labels != ["1", "2"]:
        raise ValueError("Missing final Amber minimization summary for one or both TI regions.")
    records = []
    for section in (parts[2::2] if labels else [final]):
        match = re.search(
            r"^\s*NSTEP\s+ENERGY\s+RMS\s+GMAX\s+NAME\s+NUMBER\s*\n"
            r"\s*(\d+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\d+)\s*$",
            section, re.MULTILINE,
        )
        if match is None:
            raise ValueError("Missing final Amber minimization summary.")
        steps, potential, rms, gmax, name, index = match.groups()
        energy, rms, gmax = (float(v.upper().replace("D", "E")) for v in (potential, rms, gmax))
        if not all(math.isfinite(v) for v in (energy, rms, gmax)) or min(rms, gmax) < 0:
            raise ValueError("Invalid final energy or gradient in Amber minimization.")
        records.append(dict(steps=int(steps), energy_kcal_mol=energy, rms_kcal_mol_angstrom=rms,
                            gmax_kcal_mol_angstrom=gmax, gmax_atom=name, gmax_atom_number=int(index)))
    return records


def check_sdr_minimum(mdout: Path, mdin: Path) -> None:
    deck = mdin.read_text()
    ti = bool(re.search(r"\bicfe\s*=\s*1\b", deck, re.I))
    records = final_amber_minima(mdout.read_text(), ti=ti)
    target = re.search(r"\bdrms\s*=\s*([.\d+EeDd-]+)", deck, re.I)
    if target:
        limit = float(target[1].upper().replace("D", "E"))
        # Amber prints five significant figures in its final RMS field.
        tolerance = 0.5 * 10 ** (math.floor(math.log10(limit)) - 4)
        for result in records:
            if result["rms_kcal_mol_angstrom"] > limit + tolerance:
                raise ValueError(
                    f"{mdout}: RMS force {result['rms_kcal_mol_angstrom']:g} exceeds "
                    f"{limit:g} kcal/mol/Å (GMAX {result['gmax_kcal_mol_angstrom']:g}, "
                    f"atom {result['gmax_atom_number']})."
                )


def amber_positional_controls(mdout: Path) -> dict[str, str]:
    """Read executed positional-restraint and TI mask fields from an Amber header."""
    fields = {}
    for line in amber_control_header(mdout).splitlines():
        if line.lstrip().startswith(("!", "#")):
            continue
        line = _QUOTED_OR_COMMENT.sub(lambda token: token[1] or "", line)
        for match in _CONTROL_FIELD.finditer(line):
            key, single, double, number = match.groups()
            fields[key.lower()] = "".join((single or double or number or "").split())
    return fields


def legacy_seed_has_preparation_restraints(win_dir: Path) -> bool:
    """Identify the historical mdin-00 seed that restrained extra atoms."""
    seed, production = (win_dir / name for name in ("mdin-00.out", "mdin-01.out"))
    if not seed.is_file() or not production.is_file():
        return False
    initial = amber_positional_controls(seed)
    final = amber_positional_controls(production)
    if initial.get("irest") != "0" or final.get("irest") != "1":
        return False
    if initial.get("ntr") != "1":
        return False
    return final.get("ntr") == "0" or (
        final.get("ntr") == "1" and bool(initial.get("restraintmask")) and "restraintmask" in final
        and final["restraintmask"] != initial["restraintmask"]
    )


def coion_reference_observation(mdin: Path, reference: Path | None = None) -> dict | None:
    """Read BATTER's executed co-ion group and its Cartesian reference positions."""
    header = amber_control_header(mdin)
    title = "Co-alchemical ion positional restraint"
    if title not in header or amber_positional_controls(mdin).get("ntr") != "1":
        return None
    observation = {"input": str(mdin), "centers": None}
    if reference is None:
        match = re.search(r"^\s*\|\s*REFC:\s*(\S+)", header, re.MULTILINE)
        if not match:
            return observation
        reference = Path(match[1])
        # Groupfiles run from the component directory. Independent windows
        # record paths relative to themselves, usually ../z00/eq.rst7.
        window = mdin.resolve().parent
        if not reference.is_absolute():
            grouped = re.fullmatch(r"[yz]\d+", reference.parts[0])
            reference = (window.parent if grouped else window) / reference
    observation["reference"] = str(reference)
    # Restrict this audit to the known, explicitly weighted co-ion group.
    group = re.search(rf"^\s*{title}\s*\n\s*([\d.EeDd+-]+)\s*\n((?:\s*ATOM [\d \t]+\n)+)\s*END\b",
                      header, re.MULTILINE)
    if not group or not reference.is_file():
        return observation
    indices = set()
    for card in group[2].strip().splitlines():
        pairs = [int(value) for value in card.split()[1:]]
        if len(pairs) % 2 or any(a < 1 or b < a for a, b in zip(pairs[::2], pairs[1::2])):
            return observation
        for start, end in zip(pairs[::2], pairs[1::2]):
            indices.update(range(start, end + 1))
    if not indices:
        return observation
    try:
        positions = _coion_positions(reference, tuple(sorted(indices)), reference.stat().st_mtime_ns)
        weight = float(group[1].lower().replace("d", "e"))
        if weight <= 0 or not all(math.isfinite(v) for xyz in positions for v in xyz):
            return observation
    except (ImportError, OSError, IndexError, TypeError, ValueError, KeyError, StopIteration):
        return observation
    observation["centers"] = [(idx, weight, *xyz) for idx, xyz in zip(sorted(indices), positions)]
    return observation


@lru_cache(maxsize=64)
def _coion_positions(path: Path, indices: tuple[int, ...], mtime_ns: int) -> tuple:
    """Read selected Amber ASCII or NetCDF restart positions in angstroms."""
    with path.open("rb") as stream:
        signature = stream.read(4)
    if signature.startswith((b"CDF", b"\x89HDF")):
        try:
            from netCDF4 import Dataset
            source = Dataset(path)
        except ImportError:
            from scipy.io import netcdf_file
            source = netcdf_file(path, mmap=False)
        with source as dataset:
            coordinates = dataset.variables["coordinates"]
            return tuple(tuple(map(float, coordinates[i - 1, :])) for i in indices)
    # A formatted Amber restart stores six 12-character fields per line.
    with path.open() as stream:
        next(stream)
        natom = int(next(stream).split()[0])
        if indices[-1] > natom:
            raise ValueError("Reference atom index exceeds restart atom count")
        wanted = set(indices)
        selected = []
        for row, line in enumerate(stream):
            for offset in (0, 1):
                atom = 2 * row + offset + 1
                if atom in wanted:
                    start = offset * 36
                    selected.append(tuple(float(line[start + n:start + n + 12]) for n in (0, 12, 24)))
                if atom == indices[-1]:
                    return tuple(selected)
        raise ValueError("Truncated reference coordinates")


def compare_coion_references(observations) -> dict:
    """Reject proven changes to co-ion centers, preserving unverified evidence."""
    previous = None
    unverified = []
    verified = []
    for obs in observations:
        if obs is None:
            continue
        if obs["centers"] is None:
            unverified.append(obs["input"])
            continue
        if previous is not None:
            a, b = previous["centers"], obs["centers"]
            if len(a) != len(b) or any(
                p[:2] != q[:2] or max(abs(v - w) for v, w in zip(p[2:], q[2:])) > 1e-5
                for p, q in zip(a, b)
            ):
                raise ValueError(
                    f"Incompatible co-ion positional restraint centers in {previous['input']} "
                    f"({previous['reference']}) and {obs['input']} ({obs['reference']}). "
                    "Use a common production reference or reevaluate the cross-state restraint energies."
                )
        previous = obs
        verified.append(obs["input"])
    return {"verified": verified, "unverified": unverified}


if __name__ == "__main__":
    import sys
    if sys.argv[1] == "minimum":
        try:
            check_sdr_minimum(*map(Path, sys.argv[2:]))
        except (OSError, ValueError) as exc:
            sys.exit(str(exc))
        sys.exit(0)
    planned, ref, window = map(Path, sys.argv[1:])
    segments = sorted(p for p in window.glob("md*-*.out") if re.fullmatch(r"md(?:in)?-\d+\.out", p.name))
    if legacy_seed_has_preparation_restraints(window):
        segments = [p for p in segments if p.name != "mdin-00.out"]
    try:
        evidence = compare_coion_references([
            coion_reference_observation(planned, ref),
            *(coion_reference_observation(p) for p in segments),
        ])
    except ValueError as exc:
        sys.exit(str(exc))
    if evidence["unverified"]:
        print(f"[WARN] Unverified co-ion reference coordinates: {evidence['unverified']}", file=sys.stderr)
