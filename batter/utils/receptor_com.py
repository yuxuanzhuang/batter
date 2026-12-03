"""Recover the first BATTER dummy–receptor tether from Amber production evidence."""

from pathlib import Path
import math
import re

from batter.utils.amber_controls import legacy_seed_has_preparation_restraints


def _fields(block):
    matches = list(re.finditer(r"\b(\w+)\s*=\s*", block))
    return {
        m[1].lower(): block[m.end():matches[i + 1].start() if i + 1 < len(matches) else None].strip(" ,\n")
        for i, m in enumerate(matches)
    }


def _numbers(text, cast=float):
    return [cast(v.replace("D", "E").replace("d", "e")) for v in re.split(r"[,\s]+", text.strip()) if v]


def _tether(atoms, anchors, strengths, implementation):
    if len(anchors) != 4 or len(strengths) != 2 or not atoms or any(i <= 1 for i in atoms):
        raise ValueError("Malformed Amber receptor COM group, anchors, or strengths.")
    if (not all(math.isfinite(x) for x in [*anchors, *strengths])
            or strengths[0] != strengths[1] or strengths[0] < 0):
        raise ValueError("Unsupported asymmetric or invalid receptor COM spring.")
    if not strengths[0]:
        return {"force": 0.0}
    return {"force": strengths[0], "anchors": anchors, "atoms": sorted(atoms),
            "implementation": implementation}


def _nmr_terms(disang, nread):
    text = disang.read_text()
    records = list(re.finditer(r"&rst\b(.*?)(?:&end\b|/)", text, re.I | re.S))
    if nread is not None and int(nread) != len(records):
        raise ValueError(f"{disang} contains {len(records)} records but Amber read {nread}.")
    mirrored = text.lower().find("# mirrored from cv.in")
    terms = []
    for m in records:
        fields = _fields(m[1])
        iat = _numbers(fields.get("iat", ""), int)
        if iat == [-1, -1]:
            group1 = [n for n in _numbers(fields.get("igr1", ""), int) if n != 0]
            group2 = [n for n in _numbers(fields.get("igr2", ""), int) if n != 0]
            if group2 == [1]:
                group1, group2 = group2, group1
            if group1 != [1]:
                continue
            atoms = group2
        elif mirrored >= 0 and m.start() > mirrored and len(iat) == 2 and 1 in iat:
            atoms = [i for i in iat if i != 1]
        else:
            continue
        anchors = [_numbers(fields[k])[0] for k in ("r1", "r2", "r3", "r4")]
        strengths = [_numbers(fields[k])[0] for k in ("rk2", "rk3")]
        terms.append(_tether(atoms, anchors, strengths, "NMR"))
    return terms


def _input_cv_terms(path):
    terms = []
    for m in re.finditer(r"&colvar\b(.*?)(?:^\s*/|&end\b)", path.read_text(), re.I | re.M | re.S):
        fields = _fields(m[1])
        kind = fields.get("cv_type", "").strip("'\", ").upper()
        indices = _numbers(fields.get("cv_i", ""), int)
        if kind not in {"DISTANCE", "COM_DISTANCE"} or not indices or indices[0] != 1:
            continue
        terms.append(_tether([n for n in indices[1:] if n != 0],
                             _numbers(fields["anchor_position"]),
                             _numbers(fields["anchor_strength"]), "NFE"))
    return terms


def _echo_cv_terms(header):
    terms = []
    # Group atom lists wrap over multiple lines in Amber's NFE output.
    groups = re.split(r"(?m)^\s*NFE\s*:\s*CV #\d+\s*<<", header)[1:]
    if not groups:
        return None
    for block in groups:
        kind = re.search(r"\btype\s*=\s*'([^']+)'", block)
        if kind is None:
            return None
        if kind[1] not in {"COM_DISTANCE", "DISTANCE"}:
            continue
        groups_by_number = re.findall(r"group #(\d+)\s*=\s*\(([^)]*)\)", block)
        groups_by_number = {int(k): [int(i) for i in re.findall(r"(\d+)\s*\[", v)] for k, v in groups_by_number}
        if not all(groups_by_number.get(i) for i in (1, 2)):
            return None
        if groups_by_number[1] != [1]:
            continue
        anchors = re.search(r"anchor\s*:\s*position\s*=\s*([^\n]+)", block)
        strengths = re.search(r"strength\s*=\s*([^>\n]+)", block)
        if not anchors or not strengths:
            return None
        terms.append(_tether(groups_by_number[2], _numbers(anchors[1]), _numbers(strengths[1]), "NFE"))
    return terms


def _reference(window, recorded):
    path = Path(recorded.strip("'\", "))
    local = window / path
    if local.is_file():
        return local
    if path.parent.name in {window.name, window.parent.name + "-1"}:
        relocated = window.parent / path.parent.name / path.name
        if relocated.is_file():
            return relocated
    return None


def _receptor_com(path, sampled):
    lines = []
    with path.open(errors="replace") as stream:
        for i, line in enumerate(stream):
            if i >= 8192 or re.match(r"\s*NSTEP\s*=|MBAR Energy analysis:", line):
                break
            lines.append(line)
    header = "".join(lines)
    match = re.search(r"&cntrl\b(.*?)(?:^\s*/|&end\b)", header, re.I | re.M | re.S)
    if not match:
        return None
    controls = _fields(re.sub(r"[!#].*", "", match[1]))
    nmropt = int(controls.get("nmropt", "0").strip(" ,"))
    infe = int(controls.get("infe", "0").strip(" ,"))
    terms = []
    if nmropt:
        recorded = re.search(r"Restraints will be read from file:\s*(\S+)", header, re.I)
        if not recorded:
            recorded = re.search(r"(?im)^\s*DISANG\s*=\s*(\S+)", header)
        nread = re.search(r"Number of restraints read\s*=\s*(\d+)", header, re.I)
        disang = _reference(path.parent, recorded[1] if recorded else "disang.rest")
        if disang:
            terms.extend(_nmr_terms(disang, nread[1] if nread else None))
        elif not nread or int(nread[1]) != 0:
            # The NMR file might itself contain a receptor tether.
            return None
    if infe:
        nfe_terms = _echo_cv_terms(header) if sampled else None
        if nfe_terms is None:
            cv_file = re.search(r"\bcv_file\s*=\s*['\"]([^'\"]+)['\"]", header, re.I)
            cv = _reference(path.parent, cv_file[1] if cv_file else "cv.in")
            if cv is None:
                return None
            nfe_terms = _input_cv_terms(cv)
        terms.extend(nfe_terms)
    active = [t for t in terms if t["force"]]
    if len(active) > 1:
        raise ValueError(f"Multiple active dummy–receptor COM tethers in {path}.")
    return active[0] if active else {"force": 0.0}


def sampled_receptor_com(mdout: Path):
    """Read one sampled Amber production segment. Return None for missing evidence."""
    return _receptor_com(Path(mdout), sampled=True)


def common_receptor_com(observations):
    """Verify one component's common atom group, well geometry and force."""
    result = {"restraint": None, "verified": 0, "unverified": 0}
    first = None
    for path, record in observations:
        if record is None:
            result["unverified"] += 1
            continue
        if first is not None and result["restraint"] != record:
            raise ValueError(f"Different receptor COM Hamiltonians in {first} and {path}.")
        if first is None:
            first = str(path)
            result["restraint"] = record
        result["verified"] += 1
    return result


def window_receptor_com(window: Path):
    """Recover executed production restraints, falling back to inputs for unstarted windows."""
    window = Path(window)
    mdouts = sorted(p for p in window.glob("md*-*.out") if re.fullmatch(r"(?:md|mdin)-\d+\.out", p.name))
    if legacy_seed_has_preparation_restraints(window):
        mdouts = [p for p in mdouts if p.name != "mdin-00.out"]
    if mdouts:
        return common_receptor_com((p, sampled_receptor_com(p)) for p in mdouts)["restraint"]
    for name in ("mdin-template", "mdin-01", "mdin-00", "mdin-remd-template", "mdin-batch-template"):
        mdin = window / name
        if mdin.is_file():
            return _receptor_com(mdin, sampled=False)
    return None
