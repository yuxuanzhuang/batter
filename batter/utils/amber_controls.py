"""Read executed Amber controls from molecular dynamics output headers."""

from pathlib import Path
import re


# Preserve quoted Amber masks (which use ! for negation) while stripping
# comments outside strings from the echoed Fortran namelist.
_QUOTED_OR_COMMENT = re.compile(r"""('[^']*'|"[^"]*")|!.*""")
_CONTROL_FIELD = re.compile(
    r"\b(irest|ntr|restraintmask|restraint_wt|timask1|timask2)\s*=\s*"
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
