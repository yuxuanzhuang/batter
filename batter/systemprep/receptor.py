"""Select and prepare a receptor PDB in the deposited Cartesian frame."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial import cKDTree

from batter.config.receptor import ReceptorPrepConfig


_STATES = {
    "ASP": ("ASP", "ASH"),
    "GLU": ("GLU", "GLH"),
    "HIS": ("HID", "HIE", "HIP"),
    "LYS": ("LYS", "LYN"),
    "CYS": ("CYS", "CYM", "CYX"),
}
_BASE = {
    state: base for base, variants in _STATES.items() for state in (base, *variants)
}
_BASE.update({"HSD": "HIS", "HSE": "HIS", "HSP": "HIS"})
_AMBER_ALIASES = {"HSD": "HID", "HSE": "HIE", "HSP": "HIP", "NMA": "NME"}
_PROTEIN = set(
    "ALA ARG ASN GLN GLY ILE LEU MET PHE PRO SER THR TRP TYR VAL ACE NME NMA NHE".split()
) | set(_BASE)
_WATERS = {"HOH", "WAT", "SOL", "SPC", "TIP3"}
_CAPS = {"ACE", "NME", "NMA", "NHE"}


_SIDECHAINS = {
    "ALA": "CB",
    "ARG": "CB CG CD NE CZ NH1 NH2",
    "ASN": "CB CG OD1 ND2",
    "ASP": "CB CG OD1 OD2",
    "CYS": "CB SG",
    "GLN": "CB CG CD OE1 NE2",
    "GLU": "CB CG CD OE1 OE2",
    "GLY": "",
    "HIS": "CB CG ND1 CD2 CE1 NE2",
    "ILE": "CB CG1 CG2 CD1",
    "LEU": "CB CG CD1 CD2",
    "LYS": "CB CG CD CE NZ",
    "MET": "CB CG SD CE",
    "PHE": "CB CG CD1 CD2 CE1 CE2 CZ",
    "PRO": "CB CG CD",
    "SER": "CB OG",
    "THR": "CB OG1 CG2",
    "TRP": "CB CG CD1 CD2 NE1 CE2 CE3 CZ2 CZ3 CH2",
    "TYR": "CB CG CD1 CD2 CE1 CE2 CZ OH",
    "VAL": "CB CG1 CG2",
}


def _missing_heavy_atoms(selected):
    missing = {}
    for site, atoms in selected.items():
        side = _SIDECHAINS.get(_BASE.get(site[3], site[3]))
        if side is None:
            continue
        observed = {a.name for a in atoms}
        if "OT1" in observed or "O1" in observed:
            observed.add("O")
        if site[3] == "ILE" and "CD" in observed:
            observed.add("CD1")
        absent = {"N", "CA", "C", "O"}.union(side.split()) - observed
        if absent:
            missing[_label(site)] = sorted(absent)
    return missing


@dataclass(frozen=True)
class Atom:
    line: str
    serial: int
    site: tuple  # (author chain, residue number, insertion code, residue name)
    name: str
    alt: str
    occupancy: float
    element: str
    xyz: tuple

    @classmethod
    def parse(cls, line):
        line = line.rstrip("\n").ljust(80)
        name = line[12:16].strip()
        element = line[76:78].strip().upper() or name.lstrip("0123456789")[:1].upper()
        atom = cls(
            line,
            int(line[6:11]),
            (line[21].strip(), int(line[22:26]), line[26].strip(), line[17:20].strip()),
            name,
            line[16].strip(),
            float(line[54:60].strip() or 1.0),
            element,
            tuple(float(line[i : i + 8]) for i in (30, 38, 46)),
        )
        if (
            not name
            or not np.isfinite(atom.xyz).all()
            or not math.isfinite(atom.occupancy)
        ):
            raise ValueError(
                f"Invalid PDB identity, occupancy, or coordinates at atom {atom.serial}."
            )
        return atom


def _label(site):
    chain, number, code, resname = site
    return f"{chain or '_'}:{number}{code}:{resname}"


def _model_records(text, number):
    lines = text.splitlines()
    models = [int(line[10:14]) for line in lines if line[:6].strip() == "MODEL"]
    if number not in (models or [1]) or len(models) != len(set(models)):
        raise ValueError(
            f"Model {number} missing or MODEL IDs repeated. Available models: {models or [1]}"
        )
    active = not models
    in_model = False
    coords, links, headers, ends = [], [], [], set()
    for line in lines:
        rec = line[:6].strip()
        if rec == "MODEL":
            in_model = True
            active = int(line[10:14]) == number
        elif rec == "ENDMDL":
            in_model = False
            active = False
        elif active and rec in {"ATOM", "HETATM"}:
            coords.append(Atom.parse(line))
        elif active and rec == "TER" and coords:
            ends.add(coords[-1].site)
        elif rec in {"SSBOND", "LINK", "CONECT"} and (not in_model or active):
            links.append(line)
        elif rec == "CRYST1":
            headers.append(line)
    if not coords:
        raise ValueError(f"No PDB coordinate records in model {number}.")
    if len(coords) != len({a.serial for a in coords}):
        raise ValueError(
            "Duplicate atom serials in the selected model make connectivity ambiguous."
        )
    return coords, ends, links, headers


def _select(atoms, cfg):
    groups = defaultdict(list)
    for atom in atoms:
        groups[atom.site].append(atom)
    missing = set(cfg.chains) - {site[0] for site in groups}
    if missing:
        raise ValueError(f"Unknown author chain(s): {sorted(missing)}")
    removed, decisions, selected = [], [], {}
    remove = {name.upper() for name in cfg.remove_resnames}
    for site, group in groups.items():
        if (cfg.chains and site[0] not in cfg.chains) or site[3].upper() in remove:
            removed.append(_label(site))
            continue
        alternatives = defaultdict(list)
        for atom in group:
            if atom.alt:
                alternatives[atom.alt].append(atom)
        chosen = None
        if alternatives:
            if cfg.altloc == "error":
                raise ValueError(
                    f"Alternate conformers at {_label(site)} require altloc=highest_occupancy or a curated PDB."
                )
            means = {
                label: sum(a.occupancy for a in aa) / len(aa)
                for label, aa in alternatives.items()
            }
            chosen = min(means, key=lambda label: (-means[label], label))
            decisions.append(
                {"site": _label(site), "selected": chosen, "mean_occupancies": means}
            )
        rows = [a for a in group if not a.alt or a.alt == chosen]
        if len(rows) != len({a.name for a in rows}):
            raise ValueError(f"Duplicate retained atom names at {_label(site)}.")
        selected[site] = rows
    identities = defaultdict(list)
    for site, group in selected.items():
        identities[site[:3]].append(site)
    for sites in identities.values():
        if len(sites) > 1 and any(any(a.alt for a in selected[s]) for s in sites):
            raise ValueError(
                f"Resolve alternate residue identities before preparation: {list(map(_label,sites))}"
            )
    if not any(s[3] in _PROTEIN for s in selected):
        raise ValueError("Selection contains no recognized protein residues.")
    return selected, removed, decisions


def _breaks(selected, source_ends, cfg):
    ends = set(source_ends)
    gaps = []
    polymer = [s for s in selected if s[3] in _PROTEIN]
    for left, right in zip(polymer, polymer[1:]):
        if (
            left[0] != right[0]
            or left in ends
            or left[3] in {"NME", "NMA", "NHE"}
            or right[3] == "ACE"
        ):
            ends.add(left)
            continue
        lnames = {a.name: a for a in selected[left]}
        rnames = {a.name: a for a in selected[right]}
        if "OXT" in lnames or "OT2" in lnames:
            ends.add(left)
            continue
        if "C" not in lnames or "N" not in rnames:
            raise ValueError(
                f"Missing peptide backbone endpoint between {_label(left)} and {_label(right)}."
            )
        distance = math.dist(lnames["C"].xyz, rnames["N"].xyz)
        if distance > 2.5:
            if cfg.gaps == "error":
                raise ValueError(
                    f"Unresolved peptide break {_label(left)} to {_label(right)} ({distance:.2f} Å). Choose gaps=split to make separate termini."
                )
            ends.add(left)
            gaps.append(
                {
                    "left": _label(left),
                    "right": _label(right),
                    "distance_angstrom": distance,
                }
            )
    return ends, gaps


def _connectivity(links, atoms, selected, ends):
    by_serial = {a.serial: a for a in atoms}
    kept = {a.serial for group in selected.values() for a in group}
    bonds, records = set(), []
    polymer = [s for s in selected if s[3] in _PROTEIN]
    neighbors = {(a, b) for a, b in zip(polymer, polymer[1:]) if a not in ends}

    def check(one, two):
        if one.serial not in kept and two.serial not in kept:
            return False
        if one.serial not in kept or two.serial not in kept:
            if any(
                a.alt and a.site in selected and a.serial not in kept
                for a in (one, two)
            ):
                return False
            raise ValueError(
                f"Selection cuts declared connectivity between {_label(one.site)}:{one.name} and {_label(two.site)}:{two.name}."
            )
        if one.site != two.site:
            if (
                one.name == two.name == "SG"
                and _BASE.get(one.site[3]) == _BASE.get(two.site[3]) == "CYS"
            ):
                bonds.add(tuple(sorted((one.site, two.site))))
            elif not (
                one.site[0] == two.site[0]
                and (
                    (one.name, two.name) == ("C", "N")
                    and (one.site, two.site) in neighbors
                    or (two.name, one.name) == ("C", "N")
                    and (two.site, one.site) in neighbors
                )
            ):
                raise ValueError(
                    f"Explicit cross-residue link {_label(one.site)}:{one.name}–{_label(two.site)}:{two.name} needs a bonded Amber template."
                )
        return True

    def resolve(site, name, alt=""):
        matches = [
            a for a in by_site[site] if a.name == name and (not alt or a.alt == alt)
        ]
        retained = [a for a in matches if a.serial in kept]
        if len(retained) == 1:
            return retained[0]
        if len(matches) != 1:
            raise ValueError(
                f"Ambiguous or missing {name} in declared link at {_label(site)}."
            )
        return matches[0]

    by_site = defaultdict(list)
    for atom in atoms:
        by_site[atom.site].append(atom)
    for line in links:
        rec = line[:6].strip()
        if rec in {"SSBOND", "LINK"} and any(
            line[a:b].strip() not in {"", "1555"} for a, b in ((59, 65), (66, 72))
        ):
            raise ValueError(
                f"Connectivity to a crystallographic symmetry mate requires an explicit assembled structure: {line}"
            )
        if rec == "CONECT":
            ids = [
                int(line[i : i + 5])
                for i in range(6, min(31, len(line)), 5)
                if line[i : i + 5].strip()
            ]
            if len(ids) < 2:
                continue
            if any(i not in by_serial for i in ids):
                raise ValueError(f"Unresolved atom serial in {line}")
            partners = [i for i in ids[1:] if check(by_serial[ids[0]], by_serial[i])]
            if partners:
                records.append(
                    "CONECT" + "".join(f"{i:5d}" for i in [ids[0], *partners])
                )
        elif rec == "SSBOND":
            pair = []
            for ci, ni, ii in [(15, 17, 21), (29, 31, 35)]:
                key = (
                    line[ci].strip(),
                    int(line[ni : ni + 4]),
                    line[ii : ii + 1].strip(),
                )
                keys = [s for s in by_site if s[:3] == key and _BASE.get(s[3]) == "CYS"]
                if len(keys) != 1:
                    raise ValueError(f"Missing cysteine in {line}")
                pair.append(resolve(keys[0], "SG"))
            if check(*pair):
                records.append(line)
        elif rec == "LINK":
            pair = []
            for k in [0, 30]:
                site = (
                    line[21 + k].strip(),
                    int(line[22 + k : 26 + k]),
                    line[26 + k].strip(),
                    line[17 + k : 20 + k].strip(),
                )
                pair.append(
                    resolve(site, line[12 + k : 16 + k].strip(), line[16 + k].strip())
                )
            if check(*pair):
                records.append(line)
    return bonds, list(dict.fromkeys(records))


def _renamed(atom, state, number=None):
    line = atom.line[:16] + " " + f"{state:>3}" + atom.line[20:]
    if number is not None:
        line = line[:22] + f"{number:4d} " + line[27:]
    return line


def _template_name(atom):
    if atom.site[3] in {"NME", "NMA"} and atom.name in {
        "CA",
        "CAT",
        "CH3",
        "CM",
        "C1",
        "CR",
    }:
        return "C"
    if atom.site[3] == "ILE" and atom.name == "CD":
        return "CD1"
    if atom.site[3] in _PROTEIN:
        return {"OT1": "O", "OT2": "OXT", "O1": "O", "O2": "OXT"}.get(
            atom.name, atom.name
        )
    return atom.name


def _atom_name_field(name, element):
    if len(name) < 4 and len(element) == 1 and not name[0].isdigit():
        return f" {name:<3}"
    return f"{name:<4}"


def _temporary_pdb(path, groups, ends, states, include_hydrogens=False):
    if len(groups) > 9999:
        raise ValueError(
            "This PDB preparation provider supports at most 9999 selected residues."
        )
    with path.open("w") as out:
        previous = None
        for number, (site, group) in enumerate(groups.items(), 1):
            if previous and (previous in ends or previous[0] != site[0]):
                out.write("TER\n")
            for atom in group:
                if include_hydrogens or atom.element not in {"H", "D"}:
                    line = _renamed(atom, states.get(site, site[3]), number)
                    out.write(
                        line[:12]
                        + _atom_name_field(_template_name(atom), atom.element)
                        + line[16:]
                        + "\n"
                    )
            previous = site
        out.write("TER\nEND\n")


def _initial_states(selected, bonds, histidine_default):
    states = {}
    for site, group in selected.items():
        name = site[3]
        if name not in _PROTEIN:
            continue
        if name == "HIS":
            atom_names = {a.name for a in group}
            hd, he = "HD1" in atom_names, "HE2" in atom_names
            name = (
                "HIP"
                if hd and he
                else "HID" if hd else "HIE" if he else histidine_default
            )
        atom_names = {a.name for a in group}
        if name in {"ASP", "GLU"}:
            prefix = "HD" if name == "ASP" else "HE"
            if prefix + "1" in atom_names:
                raise ValueError(
                    f"Deposited acidic proton at {_label(site)} uses oxygen 1; reassign the oxygen names and proton consistently for the Amber template."
                )
            if prefix + "2" in atom_names:
                name = "ASH" if name == "ASP" else "GLH"
        states[site] = _AMBER_ALIASES.get(name, name)
    linked = {s for pair in bonds for s in pair}
    for site in linked:
        states[site] = "CYX"
    if len(linked) != 2 * len(bonds):
        raise ValueError("A single cysteine is declared in multiple disulfides.")
    return states


def _propka_states(selected, ends, states, cfg, folder, override_sites):
    try:
        from propka.run import single
    except ImportError as exc:
        raise RuntimeError(
            "protonation=propka requires the PROPKA Python package."
        ) from exc
    temp = folder / "propka_input.pdb"
    # PROPKA addresses sites in a structure with consecutive unique numbers.
    # Restore the author IDs through this ordered mapping, including insertion codes.
    groups = {s: g for s, g in selected.items() if s[3] not in _WATERS}
    sites = list(groups)
    _temporary_pdb(temp, groups, ends, {s: _BASE.get(n, n) for s, n in states.items()})
    molecule = single(str(temp), write_pka=False)
    predictions = []
    predicted = set()
    for group in molecule.conformations[
        molecule.conformation_names[0]
    ].get_titratable_groups():
        atom = group.atom
        site = sites[int(atom.res_num) - 1]
        base = _BASE.get(site[3], site[3])
        if site not in states or group.residue_type != base:
            continue  # terminal ionization and heterogens are outside this protein side-chain policy
        pka = float(group.pka_value)
        if not np.isfinite(pka):
            raise ValueError(f"Nonfinite pKa for {_label(site)}.")
        protonated = cfg.ph <= pka
        variants = {
            "ASP": ("ASH", "ASP"),
            "GLU": ("GLH", "GLU"),
            "HIS": ("HIP", cfg.histidine_default),
            "LYS": ("LYS", "LYN"),
            "CYS": ("CYS", "CYM"),
        }
        if base in variants and states[site] != "CYX" and site not in override_sites:
            states[site] = variants[base][0 if protonated else 1]
        elif site not in override_sites and (
            (base == "ARG" and not protonated) or (base == "TYR" and not protonated)
        ):
            raise ValueError(
                f"No native Amber template configured for predicted deprotonated {base} at {_label(site)}."
            )
        if site in predicted:
            raise ValueError(
                f"Ambiguous multiple side-chain pKa predictions at {_label(site)}."
            )
        predicted.add(site)
        predictions.append({"site": _label(site), "predicted_pka": pka})
    missing = [
        s
        for s in states
        if _BASE.get(s[3]) in _STATES
        and states[s] != "CYX"
        and s not in predicted | override_sites
    ]
    if missing:
        raise ValueError(
            f"No PROPKA side-chain prediction for {', '.join(map(_label,missing))}. Supply a site override."
        )
    return predictions


def _amber_model(selected, ends, bonds, states, cfg, folder, *, hydrogens, max_serial):
    import parmed
    from parmed.periodic_table import Element

    exe = shutil.which("tleap")
    if not exe:
        candidate = Path(sys.executable).parent / "tleap"
        if candidate.is_file():
            exe = str(candidate)
    if not exe:
        raise RuntimeError(
            "Native Amber preparation requires the AmberTools tleap executable."
        )
    protein = {s: g for s, g in selected.items() if s in states}
    sites = list(protein)
    indices = {s: i for i, s in enumerate(sites, 1)}
    for site, group in protein.items():
        if site[3] not in _CAPS:
            missing = {"N", "CA", "C"} - {a.name for a in group}
            if missing:
                raise ValueError(
                    f"Native repair requires the observed N, CA, C backbone at {_label(site)}; missing {missing}."
                )
    folder.mkdir()
    _temporary_pdb(folder / "protein.pdb", protein, ends, states)
    cmds = [f"source leaprc.{cfg.receptor_ff}", "receptor = loadpdb protein.pdb"]
    cmds += [
        f"bond receptor.{indices[a]}.SG receptor.{indices[b]}.SG"
        for a, b in sorted(bonds)
    ]
    cmds += [
        "check receptor",
        "saveamberparm receptor protein.prmtop protein.inpcrd",
        "quit",
    ]
    (folder / "leap.in").write_text("\n".join(cmds) + "\n")
    job = subprocess.run(
        [exe, "-f", "leap.in"],
        cwd=folder,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if (
        job.returncode
        or "FATAL" in job.stdout.upper()
        or not (folder / "protein.inpcrd").is_file()
    ):
        raise ValueError(
            f"AmberTools could not parameterize the selected receptor: {job.stdout[-2600:]}"
        )
    model = parmed.load_file(
        str(folder / "protein.prmtop"), xyz=str(folder / "protein.inpcrd")
    )
    if len(model.residues) != len(sites):
        raise ValueError("Amber changed the number of residues during preparation.")
    coordinates = model.coordinates
    updated, added = {}, []
    for residue, site in zip(model.residues, sites):
        group = selected[site]
        retained = [a for a in group if not hydrogens or a.element not in {"H", "D"}]
        # Keep input heavy-atom coordinates and author identifiers exactly.
        heavy = {_template_name(a): a for a in group if a.element not in {"H", "D"}}
        modeled = {a.name: a for a in residue.atoms}
        for name, atom in heavy.items():
            if (
                name not in modeled
                or np.linalg.norm(coordinates[modeled[name].idx] - atom.xyz) > 0.005
            ):
                raise ValueError(
                    f"Amber changed deposited heavy atom {_label(site)}:{name}; normalize its name or template."
                )
        new_group = list(retained)
        for a in residue.atoms:
            h = a.atomic_number == 1
            if a.name in heavy or (h and not hydrogens):
                continue
            if not h and cfg.repair != "amber":
                raise ValueError(
                    f"Missing heavy atom {_label(site)}:{a.name}; choose repair=amber to build it."
                )
            max_serial += 1
            if max_serial > 99999:
                raise ValueError(
                    "Added atoms exceed the standard PDB atom-serial limit."
                )
            x, y, z = coordinates[a.idx]
            chain, num, code, resname = site
            line = (
                f"ATOM  {max_serial:5d} {_atom_name_field(a.name, Element[a.atomic_number]):4} {resname:>3} {chain:1}{num:4d}{code:1}   "
                f"{x:8.3f}{y:8.3f}{z:8.3f}{1.:6.2f}{0.:6.2f}      {group[0].line[72:76]}{Element[a.atomic_number]:>2}  "
            )
            atom = Atom.parse(line)
            added.append(atom)
            new_group.append(atom)
        updated[site] = new_group
    selected.update(updated)
    all_heavy = [
        a for group in selected.values() for a in group if a.element not in {"H", "D"}
    ]
    tree = cKDTree([a.xyz for a in all_heavy])
    for atom in added:
        if atom.element not in {"H", "D"}:
            for index in tree.query_ball_point(atom.xyz, 1.0):
                other = all_heavy[index]
                if other.serial != atom.serial:
                    raise ValueError(
                        f"Rebuilt atom {_label(atom.site)}:{atom.name} clashes within 1 Å of {_label(other.site)}:{other.name}."
                    )
    executable = Path(exe).resolve()
    prefix = executable.parent.parent
    engine = executable.parent / "teLeap"
    metadata = {
        "executable": str(executable),
        "force_field": cfg.receptor_ff,
        "engine_sha256": sha256(
            (engine if engine.is_file() else executable).read_bytes()
        ).hexdigest(),
    }
    installed = sorted((prefix / "conda-meta").glob("ambertools-*.json"))
    if installed:
        package = json.loads(installed[-1].read_text())
        metadata.update(
            {key: package[key] for key in ("version", "build") if key in package}
        )
    leaprc = prefix / "dat/leap/cmd" / f"leaprc.{cfg.receptor_ff}"
    if leaprc.is_file():
        metadata["leaprc_sha256"] = sha256(leaprc.read_bytes()).hexdigest()
    return added, max_serial, metadata


def prepare_receptor(
    source: Path, output_dir: Path, config: ReceptorPrepConfig
) -> Path:
    """Prepare one PDB in place in its source frame and atomically publish a new directory."""
    source, output = Path(source).resolve(), Path(output_dir).resolve()
    cfg = ReceptorPrepConfig.model_validate(config)
    if source.suffix.lower() not in {".pdb", ".ent"}:
        raise ValueError(
            "Native receptor preparation accepts standard PDB coordinate files (.pdb or .ent)."
        )
    raw = source.read_bytes()
    digest = sha256(raw).hexdigest()
    policy = cfg.model_dump(mode="json")
    dest = output / "receptor.pdb"
    if output.exists() and any(output.iterdir()):
        report_path = output / "preparation.json"
        if report_path.is_file():
            saved = json.loads(report_path.read_text())
            if (
                saved.get("schema_version") == 1
                and saved.get("source_sha256") == digest
                and saved.get("config") == policy
                and all(
                    (output / name).is_file()
                    and sha256((output / name).read_bytes()).hexdigest()
                    == saved.get(key)
                    for name, key in [
                        ("receptor.pdb", "receptor_sha256"),
                        ("atom_map.json", "atom_map_sha256"),
                    ]
                )
            ):
                return dest
        raise FileExistsError(
            f"Output directory contains other preparation results: {output}"
        )
    atoms, source_ends, links, headers = _model_records(raw.decode(), cfg.model)
    selected, removed, alternatives = _select(atoms, cfg)
    missing_before = _missing_heavy_atoms(selected)
    ends, gaps = _breaks(selected, source_ends, cfg)
    bonds, records = _connectivity(links, atoms, selected, ends)
    states = _initial_states(selected, bonds, cfg.histidine_default)
    overrides = {}
    for ov in cfg.overrides:
        matches = [
            s
            for s in states
            if s[:3] == (ov.chain, ov.resid, ov.icode)
            and ov.state in _STATES.get(_BASE.get(s[3]), ())
        ]
        if len(matches) != 1 or states[matches[0]] == "CYX":
            raise ValueError(
                f"Protonation override does not match one compatible unlinked residue: {ov}."
            )
        overrides[matches[0]] = ov.state
    states.update(overrides)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".batter-receptor-", dir=output.parent) as tmp:
        work = Path(tmp)
        stage = work / "result"
        stage.mkdir()
        max_serial = max(a.serial for a in atoms)
        providers = {}
        predictions = []
        rebuild_h = cfg.protonation == "propka" or bool(overrides)
        if cfg.repair == "amber" and cfg.protonation == "propka":
            _, max_serial, _ = _amber_model(
                selected,
                ends,
                bonds,
                states,
                cfg,
                work / "repair",
                hydrogens=False,
                max_serial=max_serial,
            )
        if cfg.protonation == "propka":
            predictions = _propka_states(
                selected, ends, states, cfg, work, set(overrides)
            )
            providers["propka"] = version("propka")
        if cfg.repair == "amber" or rebuild_h:
            _, _, providers["tleap"] = _amber_model(
                selected,
                ends,
                bonds,
                states,
                cfg,
                work / "amber",
                hydrogens=rebuild_h,
                max_serial=max_serial,
            )
        missing_after = _missing_heavy_atoms(selected)
        if missing_after and cfg.repair == "amber":
            raise ValueError(
                f"Amber receptor repair left missing heavy atoms: {missing_after}"
            )
        kept = {a.serial for group in selected.values() for a in group}
        original = {a.serial: a for a in atoms}
        atom_map = []
        cleared_formal_charges = []
        lines = headers + [r for r in records if not r.startswith("CONECT")]
        previous = None
        for site, group in selected.items():
            if previous and (previous in ends or previous[0] != site[0]):
                lines.append("TER")
            for a in group:
                final_name = states.get(site, site[3])
                line = _renamed(a, final_name)
                if final_name != site[3] and line[78:80].strip():
                    # Atomic formal-charge fields belong to the deposited state.
                    # Amber templates determine charges for the accepted state.
                    line = line[:78] + "  " + line[80:]
                    cleared_formal_charges.append(a.serial)
                lines.append(line)
                atom_map.append(
                    {
                        "source_serial": a.serial if a.serial in original else None,
                        "prepared_serial": a.serial,
                        "site": _label(site),
                        "atom": a.name,
                        "prepared_resname": final_name,
                    }
                )
            previous = site
        if previous:
            lines.append("TER")
        for record in records:
            if record.startswith("CONECT"):
                ids = [int(record[i : i + 5]) for i in range(6, len(record), 5)]
                if ids[0] in kept:
                    partners = [i for i in ids[1:] if i in kept]
                    if partners:
                        lines.append(
                            "CONECT" + "".join(f"{i:5d}" for i in [ids[0], *partners])
                        )
        lines.append("END")
        (stage / "receptor.pdb").write_text("\n".join(lines) + "\n")
        (stage / "atom_map.json").write_text(
            json.dumps(
                {
                    "atoms": atom_map,
                    "removed_source_serials": sorted(original.keys() - kept),
                },
                indent=2,
            )
            + "\n"
        )
        report = {
            "schema_version": 1,
            "source": str(source),
            "source_sha256": digest,
            "config": policy,
            "receptor_sha256": sha256(
                (stage / "receptor.pdb").read_bytes()
            ).hexdigest(),
            "atom_map_sha256": sha256(
                (stage / "atom_map.json").read_bytes()
            ).hexdigest(),
            "providers": providers,
            "missing_heavy_atoms_input": missing_before,
            "unresolved_heavy_atoms": missing_after,
            "sequence_scope": "observed residues; missing loops and terminal sequences are not modeled",
            "explicit_termini": sorted(_label(s) for s in source_ends if s in selected),
            "altloc_decisions": alternatives,
            "removed_residues": removed,
            "peptide_breaks": gaps,
            "disulfides": [list(map(_label, pair)) for pair in sorted(bonds)],
            "disulfide_residue_ids": [[a[:3], b[:3]] for a, b in sorted(bonds)],
            "residue_states": {
                _label(site): name
                for site, name in states.items()
                if _BASE.get(site[3])
            },
            "cleared_source_formal_charge_serials": cleared_formal_charges,
            "site_overrides": {_label(s): v for s, v in overrides.items()},
            "sidechain_pka_predictions": predictions,
            "termini_policy": "deposited caps or standard charged Amber termini when parameterized",
            "retained_nonprotein_residues": [
                _label(s) for s in selected if s not in states
            ],
            "output_atoms": len(atom_map),
            "added_atoms": sum(1 for row in atom_map if row["source_serial"] is None),
        }
        (stage / "preparation.json").write_text(json.dumps(report, indent=2) + "\n")
        try:
            os.rename(stage, output)
        except OSError:
            if output.is_dir() and (output / "preparation.json").is_file():
                # A simultaneous worker may have published the same input and policy.
                return prepare_receptor(source, output, cfg)
            raise
    return dest


def inspect_membrane_receptor(source: Path):
    """Describe the supplied membrane receptor without changing it or any separate ligand pose."""
    data = Path(source).read_bytes()
    atoms, ends, links, _ = _model_records(data.decode(), 1)
    selected, _, _ = _select(atoms, ReceptorPrepConfig())
    mobile_salts = {"SOD", "NA", "Na+", "CLA", "CL", "Cl-", "POT", "K", "K+"}
    unsupported = [s for s in selected if s[3] not in _PROTEIN | _WATERS | mobile_salts]
    if unsupported:
        raise ValueError(
            "The supplied membrane receptor contains components without a supported Amber "
            f"parameterization path: {', '.join(map(_label,unsupported))}. "
            "Provide ligand poses separately and select the intended receptor components."
        )
    ends, _ = _breaks(selected, ends, ReceptorPrepConfig(gaps="split"))
    bonds, _ = _connectivity(links, atoms, selected, ends)
    return {
        "source": str(Path(source).resolve()),
        "source_sha256": sha256(data).hexdigest(),
        "fragment_ends": sorted(ends),
        "expected_states": {
            _label(s): n for s, n in _initial_states(selected, bonds, "HIE").items()
        },
        "disulfide_residue_ids": [[a[:3], b[:3]] for a, b in sorted(bonds)],
    }


def preparation_artifacts(system_root: Path):
    """Identify native receptor artifacts from the active system-preparation manifest."""
    stage = Path(system_root) / "all-ligands"
    manifest = stage / "manifest.json"
    if not manifest.is_file():
        return None
    payload = json.loads(manifest.read_text())
    declared = payload.get("preparation", {})
    if "receptor.pdb" not in declared:
        raw = payload.get("native_membrane_receptor")
        if not raw:
            return None
        source = stage / raw["source"]
        if sha256(source.read_bytes()).hexdigest() != raw["source_sha256"]:
            raise ValueError(
                f"Supplied membrane receptor changed after packing: {source}"
            )
        return source, raw
    pdb, path = (
        stage / declared[name] for name in ("receptor.pdb", "preparation.json")
    )
    report = json.loads(path.read_text())
    if sha256(pdb.read_bytes()).hexdigest() != report.get("receptor_sha256"):
        raise ValueError(
            f"Native receptor coordinates do not match the accepted preparation in {path}."
        )
    if report.get("unresolved_heavy_atoms"):
        raise ValueError(
            f"Native receptor still has missing heavy atoms; choose repair=amber or provide a repaired structure: {report['unresolved_heavy_atoms']}"
        )
    return pdb, report


def validate_amber_receptor(structure, pdb, report, *, require_structural_water):
    """Compare the assembled physical Amber topology to the accepted receptor."""
    source, termini, _, _ = _model_records(Path(pdb).read_text(), 1)
    termini.update(tuple(site) for site in report.get("fragment_ends", []))
    groups = defaultdict(list)
    for atom in source:
        groups[atom.site].append(atom)
    expected = [s for s in groups if s[3] in _PROTEIN - _CAPS]
    actual = [r for r in structure.residues if r.name in _PROTEIN - _CAPS]
    if [r.name for r in actual] != [
        report.get("expected_states", {}).get(_label(s), s[3]) for s in expected
    ]:
        raise ValueError(
            "Amber receptor sequence or protonation states differ from the native preparation."
        )
    source_s = {(s[0], s[1], s[2]): i for i, s in enumerate(expected)}
    source_links = report.get("disulfide_residue_ids", [])
    target = {
        tuple(sorted((source_s[tuple(a)], source_s[tuple(b)]))) for a, b in source_links
    }
    residue_index = {r.idx: i for i, r in enumerate(actual)}
    bonded = {
        tuple(
            sorted(
                (residue_index[b.atom1.residue.idx], residue_index[b.atom2.residue.idx])
            )
        )
        for b in structure.bonds
        if b.atom1.name == b.atom2.name == "SG"
        and b.atom1.residue.idx in residue_index
        and b.atom2.residue.idx in residue_index
    }
    if not target.issubset(bonded):
        raise ValueError(
            f"Amber topology lost native receptor disulfides: {sorted(target-bonded)}"
        )
    protein_sites = [s for s in groups if s[3] in _PROTEIN]
    sequence_indices = {s: i for i, s in enumerate(expected)}
    expected_peptides = {
        (sequence_indices[a], sequence_indices[b])
        for a, b in zip(protein_sites, protein_sites[1:])
        if a in sequence_indices
        and b in sequence_indices
        and a not in termini
        and a[0] == b[0]
    }
    actual_peptides = set()
    for b in structure.bonds:
        a, n = b.atom1, b.atom2
        if a.name == "N":
            a, n = n, a
        if (
            (a.name, n.name) == ("C", "N")
            and a.residue is not n.residue
            and a.residue.idx in residue_index
            and n.residue.idx in residue_index
        ):
            actual_peptides.add(
                (residue_index[a.residue.idx], residue_index[n.residue.idx])
            )
    if actual_peptides != expected_peptides:
        raise ValueError(
            "Amber peptide bonds differ from the source chain termini or accepted gap policy."
        )
    if not require_structural_water:
        return
    # The box builder fits/translates the whole non-solvent system before
    # solvating. Transfer each retained solvent or ion site with that same
    # rigid transform, obtained from invariant deposited backbone landmarks.
    waters = [
        (site, atom)
        for site, group in groups.items()
        if site[3] in _WATERS
        for atom in group
        if atom.name in {"O", "OW", "OH2"}
    ]
    salt_names = {
        "SOD": "Na+",
        "NA": "Na+",
        "Na+": "Na+",
        "POT": "K+",
        "K": "K+",
        "K+": "K+",
        "CLA": "Cl-",
        "CL": "Cl-",
        "Cl-": "Cl-",
    }
    ions = [
        (site, atom)
        for site, group in groups.items()
        if site[3] in salt_names
        for atom in group
    ]
    if not waters and not ions:
        return
    coordinates = structure.coordinates
    src_xyz, dst_xyz = [], []
    for site, res in zip(expected, actual):
        lookup = {a.name: a for a in res.atoms}
        for a in groups[site]:
            if a.name in {"N", "CA", "C"} and a.name in lookup:
                src_xyz.append(a.xyz)
                dst_xyz.append(coordinates[lookup[a.name].idx])
    src_xyz, dst_xyz = np.array(src_xyz), np.array(dst_xyz)
    if len(src_xyz) < 3 or np.linalg.matrix_rank(src_xyz - src_xyz.mean(0)) < 2:
        raise ValueError(
            "Insufficient noncollinear backbone atoms to verify structural solvent."
        )
    u, _, v = np.linalg.svd((src_xyz - src_xyz.mean(0)).T @ (dst_xyz - dst_xyz.mean(0)))
    u[:, -1] *= np.linalg.det(u @ v)
    rotation = u @ v
    translation = dst_xyz.mean(0) - src_xyz.mean(0) @ rotation
    tree = {}
    claimed = defaultdict(set)
    for site, atom in waters + ions:
        species = salt_names.get(site[3], "water")
        if species not in tree:
            candidates = [
                a.idx
                for a in structure.atoms
                if (
                    (
                        species == "water"
                        and a.residue.name in _WATERS
                        and a.name in {"O", "OW", "OH2"}
                    )
                    or (species != "water" and a.residue.name == species)
                )
            ]
            if not candidates:
                raise ValueError(
                    f"Amber topology lost retained {species} at {_label(site)}."
                )
            tree[species] = cKDTree(coordinates[candidates])
        distance, index = tree[species].query(
            np.array(atom.xyz) @ rotation + translation
        )
        if distance > 0.15 or index in claimed[species]:
            raise ValueError(
                f"Amber topology lost retained {species} at {_label(site)} (nearest {distance:.2f} Å)."
            )
        claimed[species].add(index)
