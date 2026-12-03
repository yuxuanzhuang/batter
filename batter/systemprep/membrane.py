"""Pack a periodic lipid bilayer around a BATTER receptor using AmberTools."""

from __future__ import annotations

import csv
import json
import os
import re
import shutil
import subprocess
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from importlib.resources import files
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy.spatial import cKDTree

from batter.config.membrane import MembraneBuildConfig

_ATOMS = ("ATOM  ", "HETATM")


def _atoms(path: Path) -> list[str]:
    lines = path.read_text().splitlines()
    if sum(line.startswith("MODEL ") for line in lines) > 1:
        raise ValueError(f"Supply one structural model in {path}.")
    return [line for line in lines if line.startswith(_ATOMS)]


def _xyz(lines: list[str]) -> np.ndarray:
    positions = np.array(
        [[float(line[i : i + 8]) for i in (30, 38, 46)] for line in lines]
    )
    if positions.shape != (len(lines), 3) or not np.isfinite(positions).all():
        raise ValueError("Packing requires finite coordinates for each solute atom.")
    return positions


def _at_xyz(line: str, xyz) -> str:
    return line[:30] + "".join(f"{x:8.3f}" for x in xyz) + line[54:]


def _ca_records(records):
    return [
        line
        for line in records
        if line.startswith("ATOM  ")
        and line[12:16].strip() == "CA"
        and line[17:20].strip() not in {"ACE", "NMA", "NME", "NHE"}
    ]


def _orientation(source, tool, method):
    initial = _ca_records(source)
    oriented = _ca_records(tool)
    # Some MEMEMBED releases relabel a terminal cap atom. Fit only uniquely
    # identified receptor landmarks; the output always uses the original atoms.
    by_serial = {(r[6:11], r[17:20]): r for r in oriented}
    pairs = [
        (r, by_serial[(r[6:11], r[17:20])])
        for r in initial
        if (r[6:11], r[17:20]) in by_serial
    ]
    if len(by_serial) == len(oriented) and len(pairs) >= max(3, 0.95 * len(initial)):
        initial, oriented = zip(*pairs)
    elif len(initial) < 3 or [r[17:20] for r in initial] != [
        r[17:20] for r in oriented
    ]:
        raise ValueError(
            "Cannot verify oriented receptor: C-alpha residue identities differ or contain fewer than three atoms."
        )
    p, q = _xyz(initial), _xyz(oriented)
    pc, qc = p.mean(axis=0), q.mean(axis=0)
    rotation = np.eye(3)
    if method != "input":
        if np.linalg.matrix_rank(p - pc) < 2:
            raise ValueError(
                "Receptor landmarks are collinear; cannot recover its orientation."
            )
        u, _, vt = np.linalg.svd((p - pc).T @ (q - qc))
        u[:, -1] *= np.linalg.det(u @ vt)
        rotation = u @ vt
    shift = qc - pc @ rotation
    deviations = np.linalg.norm(p @ rotation + shift - q, axis=1)
    if np.max(deviations) > 0.025 or (method == "input" and abs(shift[2]) > 0.025):
        raise ValueError(
            f"Membrane orientation failed its rigid landmark check (maximum error {max(deviations):.4f} Å)."
        )
    return rotation, shift, float(np.sqrt(np.mean(deviations**2)))


def _lipid_map(species):
    with files("batter").joinpath("data/charmmlipid2amber.csv").open() as handle:
        next(handle)
        rows = [r for r in csv.DictReader(handle) if r["residue"] in species]
    maps = {}
    for name in species:
        entries = [r for r in rows if r["residue"] == name]
        if not entries:
            raise ValueError(
                f"No BATTER CHARMM-to-Amber atom mapping for lipid {name}."
            )
        # Some fragment/atom pairs repeat when both lipid tails are identical.
        maps[name] = sorted(entries, key=lambda r: int(r["order"]))
    return maps


def _ingredients(config):
    recipes = [
        config.lower_leaflet or config.lipids,
        config.upper_leaflet or config.lipids,
    ]
    if recipes[0] == recipes[1]:
        recipes = recipes[:1]
    names = "//".join(":".join(recipe) for recipe in recipes)
    ratios = "//".join(
        ":".join(str(value) for value in recipe.values()) for recipe in recipes
    )
    return names, ratios


def _serial(number):
    if number <= 99999:
        return f"{number:5d}"
    # PDB hybrid-36, retaining unique serials for large membrane systems.
    value = number - 100000 + 10 * 36**4
    if value >= 36**5:
        raise ValueError("Membrane exceeds the supported PDB atom serial range.")
    digits = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    field = ""
    for _ in range(5):
        value, rem = divmod(value, 36)
        field = digits[rem] + field
    return field


def _validate_contacts(positions, molecule_ids, lengths):
    tree = cKDTree(
        np.minimum(np.mod(positions, lengths), np.nextafter(lengths, 0.0)),
        boxsize=lengths,
    )
    pairs = tree.query_pairs(3.0, output_type="ndarray")
    molecule_ids = np.array(molecule_ids)
    delta = positions[pairs[:, 0]] - positions[pairs[:, 1]]
    image = np.rint(delta / lengths)
    # Every molecule is emitted unwrapped. Only same-image, intramolecular
    # pairs may be omitted, including mutually exclusive ligand poses.
    external = (molecule_ids[pairs[:, 0]] != molecule_ids[pairs[:, 1]]) | np.any(
        image != 0, axis=1
    )
    distances = np.linalg.norm((delta - lengths * image)[external], axis=1)
    bad = pairs[external][distances < 1.8]
    if len(bad):
        a, b = bad[0]
        raise ValueError(
            f"Packed membrane has {len(bad)} intermolecular heavy-atom contacts under 1.8 Å "
            f"across periodic boundaries (minimum {distances.min():.3f} Å), "
            f"including molecule IDs {molecule_ids[a]} and {molecule_ids[b]}. "
            "Inspect the packing, seed, padding or initial area_per_lipid_scale."
        )
    return float(distances.min()) if len(distances) else None


def _relax_packing(packed, fixed_count, inventory, lengths):
    """Resolve residual intermolecular contacts with bounded rigid-body motions."""
    from scipy.optimize import minimize
    from scipy.spatial.transform import Rotation

    sizes = [size for _, count, size in inventory for _ in range(count)]
    groups = np.repeat(np.arange(len(sizes) + 1), [fixed_count, *sizes])
    original = _xyz(packed)
    centers = (
        np.add.reduceat(original, np.cumsum([0, fixed_count, *sizes[:-1]]))
        / np.array([fixed_count, *sizes])[:, None]
    )
    local = original - centers[groups]
    heavy = np.array([_heavy(line) for line in packed])

    def coordinates(x):
        motions = np.vstack((np.zeros(6), x.reshape(-1, 6)))
        w = motions[:, 3:] / 5.0
        rotated = np.einsum(
            "aij,aj->ai", Rotation.from_rotvec(w).as_matrix()[groups], local
        )
        return centers[groups] + rotated + motions[groups, :3], rotated, w

    def objective(x, heavy_target, hydrogen_target, repulsive):
        current, rotated, w = coordinates(x)
        periodic = np.minimum(current % lengths, np.nextafter(lengths, 0.0))
        pairs = cKDTree(periodic, boxsize=lengths).query_pairs(
            heavy_target, output_type="ndarray"
        )
        a, b = pairs[groups[pairs[:, 0]] != groups[pairs[:, 1]]].T
        delta = current[a] - current[b]
        delta -= lengths * np.rint(delta / lengths)
        distances = np.linalg.norm(delta, axis=1)
        heavy_pairs = heavy[a] & heavy[b]
        targets = np.where(heavy_pairs, heavy_target, hydrogen_target)
        active = distances < targets
        a, b = a[active], b[active]
        overlap = targets[active] - distances[active]
        weight = np.where(heavy_pairs[active], 6.0, 1.0)
        distances = np.maximum(distances[active], 1.0e-8)
        if repulsive:
            # Repulsive branch of Lennard-Jones, shifted to zero at each cutoff.
            ratio = (targets[active] / distances) ** 6
            pair_energy = np.sum((ratio - 1.0) ** 2)
            slope = 12.0 * ratio * (ratio - 1.0) / distances
        else:
            pair_energy = 0.5 * np.sum(weight * overlap**2)
            slope = weight * overlap
        forces = (slope / distances)[:, None] * delta[active]
        gradient = np.zeros((len(sizes) + 1, 6))
        np.add.at(gradient[:, :3], groups[a], -forces)
        np.add.at(gradient[:, :3], groups[b], forces)
        torque = gradient[:, 3:]
        np.add.at(torque, groups[a], np.cross(rotated[a], -forces))
        np.add.at(torque, groups[b], np.cross(rotated[b], forces))
        theta = np.linalg.norm(w, axis=1)
        # Transpose of the SO(3) left Jacobian maps a world-frame torque
        # onto derivatives with respect to the bounded rotation vector.
        first = np.cross(w, torque)
        aa = np.full(len(w), 0.5)
        bb = np.full(len(w), 1.0 / 6.0)
        finite = theta > 1.0e-4
        angles = theta[finite]
        aa[finite] = (1 - np.cos(angles)) / angles**2
        bb[finite] = (angles - np.sin(angles)) / angles**3
        torque[:] = (
            torque - aa[:, None] * first + bb[:, None] * np.cross(w, first)
        ) / 5.0
        penalty = 0.0001
        value = pair_energy + 0.5 * penalty * np.sum(x**2)
        return value, gradient[1:].ravel() + penalty * x

    initial = np.zeros(6 * len(sizes))
    limits = ([(-4.0, 4.0)] * 3 + [(-2.5, 2.5)] * 3) * len(sizes)
    options = {"maxiter": 180, "ftol": 1.0e-10, "gtol": 1.0e-5}
    result = minimize(
        objective,
        initial,
        args=(2.45, 1.30, False),
        jac=True,
        method="L-BFGS-B",
        bounds=limits,
        options=options,
    )
    # Prioritize the remaining short contacts without competition from already
    # separated atom pairs. Keep the same per-molecule motion bounds.
    result = minimize(
        objective,
        result.x,
        args=(2.1, 1.05, True),
        jac=True,
        method="L-BFGS-B",
        bounds=limits,
        options=options,
    )
    coords, _, rotation_vectors = coordinates(result.x)
    shifts = result.x.reshape(-1, 6)[:, :3]
    # Audit the written precision and every periodic interface.
    stored = coords.round(3)
    closest = _validate_contacts(stored[heavy], groups[heavy], lengths)
    pairs = cKDTree(stored % lengths, boxsize=lengths).query_pairs(
        0.8, output_type="ndarray"
    )
    if np.any(groups[pairs[:, 0]] != groups[pairs[:, 1]]):
        raise ValueError(
            "Unresolved intermolecular contact under 0.8 Å involving a hydrogen."
        )
    return [_at_xyz(line, point) for line, point in zip(packed, stored)], {
        "maximum_translation_angstrom": float(np.linalg.norm(shifts, axis=1).max()),
        "maximum_rotation_deg": float(
            np.rad2deg(np.linalg.norm(rotation_vectors, axis=1).max())
        ),
        "closest_heavy_contact_within_3_A": closest,
        "iterations": int(result.nit),
    }


def _heavy(line):
    element = line[76:78].strip() or line[12:16].strip().lstrip("0123456789")[:1]
    return element.upper() not in {"H", "D"}


def _restore_lipid(template, placed):
    """Restore all hydrogen positions from the rigid transform of the heavy atoms."""
    whole = _xyz(template)
    reference = whole[[_heavy(line) for line in template]]
    positions = _xyz(placed)
    origin, target = reference.mean(axis=0), positions.mean(axis=0)
    u, _, vt = np.linalg.svd((reference - origin).T @ (positions - target))
    u[:, -1] *= np.linalg.det(u @ vt)
    rotation = u @ vt
    if (
        np.max(
            np.linalg.norm((reference - origin) @ rotation + target - positions, axis=1)
        )
        > 0.003
    ):
        raise ValueError(
            "Packmol lipid coordinates do not match the rigid AmberTools template."
        )
    return [
        _at_xyz(line, point)
        for line, point in zip(template, (whole - origin) @ rotation + target)
    ]


def _seed_leaflet(worker, directory, blocks, bounds, upper, seed):
    """Distribute upright lipid templates before Packmol optimizes their poses."""
    from scipy.spatial.transform import Rotation

    rng = np.random.default_rng(seed + int(upper))
    sign = 1 if upper else -1
    lengths = bounds[1] - bounds[0]
    fixed = [line for line in _atoms(worker / "fixed.pdb") if _heavy(line)]
    obstacles = _xyz(fixed)
    layer = obstacles[(sign * obstacles[:, 2] > 0) & (sign * obstacles[:, 2] < 23)]
    axes = [
        np.arange(lo + 2.0, hi - 2.0, 0.8)
        for lo, hi in zip(bounds[0, :2], bounds[1, :2])
    ]
    grid = np.stack(np.meshgrid(*axes), axis=-1).reshape(-1, 2)
    if not len(grid):
        raise ValueError("Cannot place lipid sites in the specified lateral cell.")
    if len(layer):
        free = (
            cKDTree(layer[:, :2] % lengths[:2], boxsize=lengths[:2]).query(
                grid % lengths[:2]
            )[0]
            + 2.5
        )
    else:
        free = np.full(len(grid), lengths[:2].max())
    free += rng.uniform(0, 0.01, size=len(grid))
    ingredients, templates, maps, starts = [], {}, {}, {}
    for block in blocks:
        name = block[1]
        n = int(re.search(r"(?im)^\s*number\s+(\d+)", block[2])[1])
        ingredients.extend([name] * n)
        template = _atoms(worker / name)
        indices = [i for i, line in enumerate(template, 1) if _heavy(line)]
        anchors = [
            [int(i) - 1 for i in match.split()]
            for match in re.findall(r"(?im)^[ \t]*atoms[ \t]+([0-9 \t]+)$", block[2])
        ]
        if len(anchors) != 2:
            raise ValueError(
                f"Cannot identify lipid head and tail constraints for {name}."
            )
        xyz = _xyz(template)
        axis = xyz[anchors[0]].mean(0) - xyz[anchors[1]].mean(0)
        alignment, _ = Rotation.align_vectors(
            [[0.0, 0.0, sign]], [axis / np.linalg.norm(axis)]
        )
        oriented = alignment.apply(xyz - xyz[np.array(indices) - 1].mean(0))
        target_z = sign * 20.0 - oriented[anchors[0], 2].mean()
        heavy_positions = oriented[np.array(indices) - 1]
        templates[name] = (heavy_positions, target_z)
        maps[name] = {i: j for j, i in enumerate(indices, 1)}
        starts[name] = []
        (directory / name).write_text(
            "\n".join(
                [
                    _at_xyz(template[i - 1], point)
                    for i, point in zip(indices, heavy_positions)
                ]
                + ["END"]
            )
            + "\n"
        )
    rng.shuffle(ingredients)
    for name in ingredients:
        anchor = grid[np.argmax(free)]
        xy_delta = grid - anchor
        xy_delta -= lengths[:2] * np.rint(xy_delta / lengths[:2])
        free = np.minimum(free, np.linalg.norm(xy_delta, axis=1))
        base, z = templates[name]
        center = np.r_[anchor, z]
        angles = rng.uniform(0, 2 * np.pi) + np.arange(16) * 2 * np.pi / 16
        initial = Rotation.from_euler("z", -angles).as_matrix()
        candidates = np.einsum("rij,aj->rai", initial, base) + center
        tree = cKDTree(obstacles % lengths, boxsize=lengths)
        neighbor = tree.query(candidates.reshape(-1, 3) % lengths)[0].reshape(
            len(angles), -1
        )
        cost = np.sum(np.maximum(3.0 - neighbor, 0) ** 2, axis=1)
        excursion = np.maximum(bounds[0] - candidates, 0) + np.maximum(
            candidates - bounds[1], 0
        )
        best = np.argmin(cost + np.sum(excursion**2, axis=(1, 2)))
        starts[name].append([*center, angles[best], 0, 0])
        obstacles = np.vstack([obstacles, candidates[best]])
    for name, values in starts.items():
        np.savetxt(directory / (name + ".start"), values, fmt="%.6f")
    return maps


def _segments(worker, script, bounds, packmol, env, fixed_count):
    """Pack the leaflets and water slabs independently with periodic xy contacts."""
    blocks = list(
        re.finditer(
            r"(?ims)^structure\s+(\S+)\s*\n(.*?)^end structure[^\S\n]*$", script
        )
    )
    header = script[: blocks[0].start()]
    fixed = next(block.group(0) for block in blocks if block[1] == "fixed.pdb")
    groups = {}
    for block in blocks:
        filename = block[1]
        if filename == "fixed.pdb":
            continue
        plane = re.search(
            r"(?im)^\s*(?:below|above|over) plane\s+0\.?\s+0\.?\s+1\.?\s+([-+.\d]+)",
            block[2],
        )
        if not plane:
            raise ValueError(f"No leaflet or water plane defined for {filename}.")
        upper = float(plane[1]) > 0
        water = filename == "WAT.pdb"
        groups.setdefault((upper, water), []).append(block)
    water_edges = {}
    for (upper, water), group in groups.items():
        if water:
            water_edges[upper] = float(
                re.search(
                    r"(?im)^\s*(?:below|above|over) plane.*?([-+.\d]+)\s*$", group[0][2]
                )[1]
            )

    def pack(item):
        (upper, water), group = item
        label = ("upper" if upper else "lower") + ("-water" if water else "-lipid")
        directory = worker / label
        directory.mkdir()
        (directory / "fixed.pdb").symlink_to(worker / "fixed.pdb")
        if water:
            (directory / "WAT.pdb").symlink_to(worker / "WAT.pdb")
            atom_maps = {}
        else:
            seed = int(re.search(r"(?im)^seed\s+(\d+)", script)[1])
            atom_maps = _seed_leaflet(worker, directory, group, bounds, upper, seed)
        # A half-tolerance on each shared face keeps molecules in independent
        # slabs apart, including water against its periodic z image.
        surfaces = [
            (bounds[0, 2], water_edges[False]),
            (water_edges[False], 0.0),
            (0.0, water_edges[True]),
            (water_edges[True], bounds[1, 2]),
        ]
        slab_index = {
            (False, True): 0,
            (False, False): 1,
            (True, False): 2,
            (True, True): 3,
        }
        lo, hi = surfaces[slab_index[upper, water]]
        inputs = []
        for block in group:
            constraints = f"  above plane 0. 0. 1. {lo + 1.0:.3f}\n  below plane 0. 0. 1. {hi - 1.0:.3f}\n"
            text = block.group(0)
            if not water:

                def remap(match):
                    return "  atoms " + " ".join(
                        str(atom_maps[block[1]][int(i)]) for i in match[1].split()
                    )

                text = re.sub(r"(?im)^[ \t]*atoms[ \t]+([0-9 \t]+)$", remap, text)
                configured_radius = re.search(r"(?im)^\s*radius\s+([\d.]+)\s*$", text)
                if configured_radius:
                    text = text.replace(configured_radius[0], "")
                radius = max(
                    1.3, float(configured_radius[1]) if configured_radius else 0.0
                )
                constraints += f"  radius {radius}\n  restart_from {block[1]}.start\n"
            inputs.append(text.replace("end structure", constraints + "end structure"))
        native = directory / "native.inp"
        native.write_text(
            re.sub(
                r"(?im)^(\s*nloop)\s+\d+",
                r"\g<1> 20",
                header + fixed + "\n" + "\n".join(inputs) + "\n",
            )
        )
        with native.open() as stdin, (directory / "packmol.log").open("w") as log:
            result = subprocess.run(
                [packmol],
                cwd=directory,
                env=env,
                stdin=stdin,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=1800,
            )
        log = (directory / "packmol.log").read_text()
        if result.returncode and not (
            result.returncode == 173 and "ENDED WITHOUT PERFECT PACKING" in log
        ):
            raise RuntimeError(
                f"Periodic Packmol failed ({result.returncode}); see {directory/'packmol.log'}"
            )
        packed = _atoms(directory / "packed.pdb")
        return group, packed, result.returncode

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(pack, groups.items()))
    by_block = {}
    fixed_atoms = None
    statuses = []
    for group, packed, code in results:
        statuses.append(code)
        if fixed_atoms is None:
            fixed_atoms = packed[:fixed_count]
        elif packed[:fixed_count] != fixed_atoms:
            raise ValueError("Different packing slabs disagree on fixed solute atoms.")
        cursor = fixed_count
        for block in group:
            count = int(re.search(r"(?im)^\s*number\s+(\d+)", block[2])[1])
            template = _atoms(worker / block[1])
            if block[1] == "WAT.pdb":
                size = count * len(template)
                by_block[block.start()] = packed[cursor : cursor + size]
            else:
                nheavy = sum(_heavy(line) for line in template)
                size = count * nheavy
                restored = []
                for pos in range(cursor, cursor + size, nheavy):
                    restored.extend(
                        _restore_lipid(template, packed[pos : pos + nheavy])
                    )
                by_block[block.start()] = restored
            cursor += size
        if cursor != len(packed):
            raise ValueError(
                "Packmol slab inventory disagrees with its generated deck."
            )
    return (fixed_atoms or []) + [
        line
        for block in blocks
        if block[1] != "fixed.pdb"
        for line in by_block[block.start()]
    ], statuses


def build_membrane(
    protein_pdb: Path,
    workdir: Path,
    config: MembraneBuildConfig,
    *,
    ligand_pdbs: Sequence[Path] = (),
) -> Path:
    """Build a lipid/water reference; BATTER's subsequent Amber box step places ions.

    Optional ligand poses reserve packing space and are staged by BATTER after
    receptor alignment. Input receptor atoms, chain breaks and CONECT records
    are copied into the product under one verified rigid transformation.
    """
    protein_pdb, workdir = Path(protein_pdb), Path(workdir).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    worker = Path(tempfile.mkdtemp(prefix="pack-", dir=workdir))
    home = worker / "home"
    home.mkdir()
    executable, packmol = shutil.which("packmol-memgen"), shutil.which("packmol")
    if not executable or not packmol:
        raise FileNotFoundError(
            "Native membrane preparation requires AmberTools packmol-memgen and packmol on PATH."
        )
    env = dict(os.environ, HOME=str(home), OMP_NUM_THREADS="1")
    maps = _lipid_map(config.lipid_names)
    receptor = _atoms(protein_pdb)
    aux = [line for path in ligand_pdbs for line in _atoms(Path(path))]
    cloud = receptor + aux
    xyz = _xyz(cloud)
    # memgen estimates leaflet occupancy using the receptor. Reinsert the
    # original atomic description (including H and bound ligand poses) in its
    # fixed Packmol block so the worker can never rewrite the actual solute.
    shutil.copy2(protein_pdb, worker / "source.pdb")
    names, ratios = _ingredients(config)
    argv = [
        executable,
        "--pdb",
        "source.pdb",
        "--lipids",
        names,
        "--ratio",
        ratios,
        "--dist",
        str(config.lateral_padding),
        "--dist_wat",
        str(config.water_padding),
        "--apl_offset",
        str(config.area_per_lipid_scale),
        "--notprotonate",
        "--keepligs",
        "--nocounter",
        "--pbc",
        "--keep",
        "--notrun",
        "--noprogress",
        "--output",
        "packed.pdb",
    ]
    if config.orientation == "input":
        argv.append("--preoriented")
    elif config.orientation == "ppm":
        argv.append("--ppm")
    with (worker / "memgen.log").open("w") as log:
        result = subprocess.run(
            argv, cwd=worker, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=900
        )
    deck = worker / "packmol.inp"
    # memgen v2026 exits 1 for a successful --notrun; accept its explicit completion only.
    if (
        not deck.is_file()
        or result.returncode not in (0, 1)
        or (
            result.returncode
            and "script generated can be run"
            not in (worker / "memgen.log").read_text().lower()
        )
    ):
        raise RuntimeError(
            f"packmol-memgen failed ({result.returncode}); see {worker/'memgen.log'}"
        )
    rotation, shift, rmsd = _orientation(
        receptor, _atoms(worker / "PROT0.pdb"), config.orientation
    )
    packed_xyz = xyz @ rotation + shift
    fixed = [_at_xyz(line, point) for line, point in zip(cloud, packed_xyz)]
    (worker / "fixed.pdb").write_text("\n".join(fixed) + "\nEND\n")
    script = deck.read_text()
    if len(re.findall(r"^structure PROT0\.pdb\s*$", script, re.M | re.I)) != 1:
        raise ValueError("Unexpected Packmol deck: missing or repeated fixed receptor.")
    script = re.sub(r"(?im)^structure PROT0\.pdb\s*$", "structure fixed.pdb", script)
    pbc = re.search(r"(?im)^pbc\s+([^\n]+)", script)
    if not pbc:
        raise ValueError(
            "Installed AmberTools did not generate a periodic Packmol deck."
        )
    bounds = np.array([float(x) for x in pbc[1].split()]).reshape(2, 3)
    lengths = bounds[1] - bounds[0]
    if (
        not np.isfinite(bounds).all()
        or np.any(lengths <= 0)
        or np.any(packed_xyz.min(axis=0) < bounds[0])
        or np.any(packed_xyz.max(axis=0) > bounds[1])
    ):
        raise ValueError(
            "Periodic membrane cell does not enclose all protein and ligand atoms; increase padding."
        )
    script = f"seed {config.seed}\n" + script
    (worker / "native.inp").write_text(script)
    inventory = []
    expected_leaflets = {"upper": Counter(), "lower": Counter()}
    for filename, block in re.findall(
        r"(?ims)^structure\s+(\S+)\s*\n(.*?)^end structure\s*$", script
    ):
        species = Path(filename).stem
        number = int(re.search(r"(?im)^\s*number\s+(\d+)", block)[1])
        if species == "fixed":
            continue
        if species not in maps and species != "WAT":
            raise ValueError(f"Unexpected packed species {species}.")
        template = _atoms(worker / filename)
        if species in maps:
            expected = [row["replace"].split() for row in maps[species]]
            actual = [[line[12:16].strip(), line[17:21].strip()] for line in template]
            if expected != actual:
                raise ValueError(
                    f"The {species} template differs from BATTER's atom mapping."
                )
        plane = re.search(
            r"(?im)^\s*(?:below|above|over) plane\s+0\.?\s+0\.?\s+1\.?\s+([-+.\d]+)",
            block,
        )
        if not plane:
            raise ValueError(f"Missing leaflet plane for {filename}.")
        expected_leaflets["upper" if float(plane[1]) > 0 else "lower"][
            species
        ] += number
        inventory.append((species, number, len(template)))
    packed, packing_exit_codes = _segments(
        worker, script, bounds, packmol, env, len(fixed)
    )
    if len(packed) != len(fixed) + sum(n * size for _, n, size in inventory):
        raise ValueError(
            "Packmol output inventory disagrees with requested molecule counts."
        )
    if not np.allclose(_xyz(packed[: len(fixed)]), packed_xyz, atol=0.0011, rtol=0):
        raise ValueError("Packmol moved or reordered fixed solute atoms.")

    packed, relaxation = _relax_packing(packed, len(fixed), inventory, lengths)
    output = [
        f"CRYST1{lengths[0]:9.3f}{lengths[1]:9.3f}{lengths[2]:9.3f}{90.:7.2f}{90.:7.2f}{90.:7.2f} P 1           1"
    ]
    protein_records = protein_pdb.read_text().splitlines()
    output[:0] = [
        line for line in protein_records if line.startswith(("SSBOND", "LINK  "))
    ]
    cursor = 0
    conect = []
    for line in protein_records:
        if line.startswith(_ATOMS):
            output.append(fixed[cursor])
            cursor += 1
        elif line.startswith("TER"):
            output.append(line)
        elif line.startswith("CONECT"):
            conect.append(line)
    output.append("TER")
    serial = max(int(line[6:11]) for line in receptor)
    cursor = len(fixed)
    leaflets = {"upper": Counter(), "lower": Counter()}
    mol_index = 0
    for species, count, size in inventory:
        for _ in range(count):
            mol_index += 1
            block = packed[cursor : cursor + size]
            cursor += size
            coords = _xyz(block)
            side = "upper" if coords[:, 2].mean() > 0 else "lower"
            leaflets[side][species] += 1
            if species != "WAT":
                head_names = {"P"} if species != "CHL1" else {"O3"}
                head = [
                    i
                    for i, row in enumerate(maps[species])
                    if row["search"].split()[0] in head_names
                ]
                if not head:
                    raise ValueError(
                        f"Cannot identify an outward-facing head atom for {species}."
                    )
                direction = 1 if side == "upper" else -1
                if direction * (coords[head, 2].mean() - coords[:, 2].mean()) <= 0:
                    raise ValueError(
                        f"{species} head group faces into the {side} leaflet."
                    )
            for i, line in enumerate(block):
                serial += 1
                field = maps[species][i]["search"] if species != "WAT" else line[12:21]
                chain = "W" if species == "WAT" else "M"
                resid = (mol_index - 1) % 9999 + 1
                line = f"ATOM  {_serial(serial)} {field}{chain}{resid:4d}" + line[26:]
                output.append(line)
            output.append("TER")
    for leaflet, recipe in (
        ("lower", config.lower_leaflet or config.lipids),
        ("upper", config.upper_leaflet or config.lipids),
    ):
        observed = set(leaflets[leaflet])
        if observed != set(recipe) | {"WAT"}:
            raise ValueError(
                f"Packed {leaflet} leaflet has {sorted(observed)}; requested {sorted(recipe)} and water."
            )
    if leaflets != expected_leaflets:
        raise ValueError(
            f"Packed and requested leaflet inventories differ: {leaflets} vs {expected_leaflets}."
        )
    report = {
        "method": "packmol-memgen",
        "orientation": config.orientation,
        "area_per_lipid_scale": config.area_per_lipid_scale,
        "seed": config.seed,
        "rotation_row_vectors": rotation.tolist(),
        "translation_angstrom": shift.tolist(),
        "ca_fit_rmsd_angstrom": rmsd,
        "cell_angstrom": lengths.tolist(),
        "cell_angles_deg": [90.0] * 3,
        "leaflets": leaflets,
        "protein_atoms": len(receptor),
        "ligand_exclusion_atoms": len(aux),
        "periodic_contacts_below_1.8_A": 0,
        "added_ions": 0,
        "ionization_stage": "BATTER Amber box construction",
        "worker": worker.name,
        "packing_exit_codes": packing_exit_codes,
        "rigid_contact_relaxation": relaxation,
    }
    (worker / "membrane.json").write_text(json.dumps(report, indent=2) + "\n")
    (worker / "membrane.pdb").write_text("\n".join(output + conect + ["END"]) + "\n")
    (worker / "membrane.json").replace(workdir / "membrane.json")
    (worker / "membrane.pdb").replace(workdir / "membrane.pdb")
    return workdir / "membrane.pdb"
