"""Emit the CPU container dependencies from BATTER's native environment."""
from pathlib import Path

import yaml

source = Path(__file__).resolve().parents[2] / "environment.yml"
dependencies = yaml.safe_load(source.read_text())["dependencies"]
omitted = {"vmd", "pytest", "pytest-xdist", "pytest-snapshot", "pytest-cov"}
runtime = [s for s in dependencies if isinstance(s, str) and s.split()[0] not in omitted]
runtime.extend(["plumed", "conda-pack", "propka", "prolif", "quantities=0.16.4", "ml_dtypes<0.6", "reportlab=4.5.1"])
print(yaml.safe_dump({"channels": ["conda-forge"], "dependencies": runtime}))
