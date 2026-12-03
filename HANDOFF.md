# Continue the ADRB2–G1I SDR pilot (远程试跑交接)

Use this branch's BATTER installation on the Slurm cluster. The receptor, docked G1I, submission script and physical endpoint replay (物理端点复算) are in this checkout. The next experiment is full membrane equilibration followed by three short simultaneous decoupling and recoupling (SDR，同时去耦与重耦) windows on licensed Amber GPUs. The configuration selects both Slurm partitions (作业分区) as a comma-separated list, `rondror,owners`. Each submission requests one job eligible for either partition.

## Stage the inputs (准备输入)

From the repository root on a Linux filesystem shared with the compute nodes, run the following once in an activated BATTER environment. If using a separate scratch filesystem, set `work` to a new directory there. Configure the site's Amber and PLUMED environment in the BATTER Slurm headers before submitting. [Slurm headers](docs/cookbook/slurm_headers.rst)

```bash
work="$PWD/adrb2-g1i-work"
mkdir "$work"
cp -L examples/adrb2_sdr/{receptor.pdb,G1I.sdf,inputs.sha256,submit.sh} "$work/"
cp examples/adrb2_sdr_pilot.yaml "$work/"
cd "$work"
sha256sum -c inputs.sha256
batter run adrb2_sdr_pilot.yaml --dry-run --run-id g1i-stage
```

## Submit and inspect (提交与检查)

1. Run `./submit.sh equil`. Save the Slurm job ID. Inspect the manager and simulation logs under the run and submission directories. Use `squeue -u "$USER" -p rondror,owners` to see active jobs and `sacct -j JOB_ID` with the returned numeric ID to inspect job state and exit code.
2. After equilibration completes, check the final minimization gradient (能量最小化梯度), bilayer dimensions, active atom masks and actual production restraints. In particular, verify that protein positional and center-of-mass restraints are off and that the bulk ligand stays in water. The guide gives the expected force, composition and geometry checks. [Scientific handoff](docs/cookbook/sdr_handoff.rst)
3. Run `./submit.sh pilot` from the same directory to resume `g1i-pilot` with λ = 0, 0.5 and 1. Check finite cross-state energies, restart continuity and completion in each window before planning a full binding free-energy calculation. To select a single partition explicitly, pass it as the second argument, for example `./submit.sh pilot owners`.

## Reproduce the energy comparison (复算能量)

The repository contains the checked Amber system, reference energies, archive checksum and both evaluation scripts. Start from `examples/adrb2_sdr/replay/` and follow section 3 of the guide. The archive's portable metadata uses the local default Slurm header directory. Its physical topologies, coordinates, minimized restart and diagnostic window inputs reproduce the reviewed files. The local Apptainer candidate for code revision `764742d691a7` supports this CPU replay. Use the branch checkout for the updated Slurm submission path. [Replay files](examples/adrb2_sdr/replay/) · [Energy checks and next experiments](docs/cookbook/sdr_handoff.rst)
