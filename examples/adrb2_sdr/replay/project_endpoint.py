"""Export a physical single-copy projection of a two-copy BATTER z system."""
import argparse
from pathlib import Path

import parmed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("topology")
    parser.add_argument("coordinates")
    parser.add_argument("resname")
    parser.add_argument("outdir", type=Path)
    args = parser.parse_args()
    for active in ("site", "bulk"):
        system = parmed.load_file(args.topology, xyz=args.coordinates)
        residues = [r for r in system.residues if r.name.upper() == args.resname.upper()]
        if len(residues) != 2:
            raise ValueError(f"Expected precisely two copies of {args.resname}")
        inactive = residues[1 if active == "site" else 0].idx + 1
        system.strip(f":{inactive}")
        directory = args.outdir / active
        directory.mkdir(parents=True, exist_ok=True)
        system.save(str(directory / "physical.prmtop"), overwrite=True)
        system.save(str(directory / "physical.rst7"), overwrite=True)


if __name__ == "__main__":
    main()
