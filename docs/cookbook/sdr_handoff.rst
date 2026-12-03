Remote handoff for the ADRB2–G1I pilot (远程试跑交接)
=====================================================

Start with the charged G1I ligand in the β₂ adrenergic receptor (ADRB2，β₂ 肾上腺素受体).
The first open question is whether Amber PMEMD can equilibrate the freshly built
membrane and propagate both physical endpoints and the midpoint of the
simultaneous decoupling and recoupling (SDR，同时去耦与重耦) calculation.
BATTER code revision ``764742d691a7`` passed same-coordinate energy checks
against az_mdrun ``0764d4966e67``. Full-duration membrane equilibration,
licensed GPU production and restart on this new model remain to be demonstrated.

1. Stage a fresh system (准备新体系)
------------------------------------

On branch ``review/az-mdrun-correctness``, use
:download:`adrb2_sdr_pilot.yaml <../../examples/adrb2_sdr_pilot.yaml>`.
Copy the YAML and the contents listed below from the checkout into a fresh
working directory. The input pair shares one coordinate frame. From the
repository root in the branch's BATTER environment on Linux:

.. code-block:: bash

   work="$PWD/adrb2-g1i-work"
   mkdir "$work"
   cp -L examples/adrb2_sdr/{receptor.pdb,G1I.sdf,inputs.sha256,submit.sh} "$work/"
   cp examples/adrb2_sdr_pilot.yaml "$work/"
   cd "$work"
   sha256sum -c inputs.sha256
   batter run adrb2_sdr_pilot.yaml --dry-run --run-id g1i-stage

The dry run (试运行) stops at the first simulation submission. Use the public
``protocol: abfe`` entry point for the two-copy ``z`` leg.
Inspect the execution under ``pilot-runs/executions/g1i-stage/``. Check
the receptor chain and sequence gap, the +1 ligand protonation state, pose
alignment, realized leaflet counts, salt, periodic cell and shortest periodic
contacts. Confirm that the bulk ligand sits in water outside the protein and
bilayer when its second copy is generated. Compare against the archived system:

* The physical preparation contained 96,977 atoms and 98 upper / 99 lower
  POPC lipids. The two-copy system contained 99,889 atoms, 197 POPC, 22,912
  waters, 17 sodium and 22 chloride ions. Both coupled endpoints carried
  approximately +0.00000182 elementary charges. Sum the active endpoint
  charges with their coupling masks. The raw topology contains both ligands.
* The bulk ligand's nearest receptor and lipid heavy atoms in the archived
  box were 30.48 and 40.39 Å away. Fresh packing can change atom numbers and
  distances. Inspect leaflet density, periodic images and the identities of
  nearby atoms if the composition or geometry changes appreciably.

See :doc:`receptor_preparation` and :doc:`native_membrane` for atom maps
and packing records.

2. Qualify equilibration and three windows (验证平衡与三个窗口)
---------------------------------------------------------------

Use a licensed Amber GPU installation with generalized thermodynamic integration
(GTI，广义热力学积分), a PLUMED-enabled Amber executable for membrane heating
and site-configured Slurm headers. Confirm the executable and kernel versions
in the actual job environment. The local Apptainer candidate supplies the CPU
tools for the build and physical energy replay. Its SANDER executable rejects
the production GTI controls. See :doc:`amber_compilation` and :doc:`slurm_headers`.

.. code-block:: bash

   ./submit.sh equil

The launcher passes ``--partition rondror,owners`` to BATTER. Slurm may place
the manager and each simulation job on either eligible partition. Check
the following before starting production:

* Read the final root-mean-square gradient (均方根梯度) in ``mini2.complete.json``.
  The named profile requires ≤ 0.239006 kcal/mol/Å before heating. The archived
  physical and two-copy preparations reached 0.22799 and 0.23478 respectively.
  For a large residual force, locate its atom and inspect periodic contacts,
  missing connectivity, and lipid rings. Repeat minimization after a repair.
* Complete the membrane profile at the specified temperature. Check the 100 ps
  constant-volume (NVT，恒容恒温) stage and the 200, 1000 and 1000 ps
  constant-pressure (NPT，恒压恒温) stages, followed by the configured
  equilibration. Confirm that the lipid-head restraint ends before the first
  pressure move. Examine temperature, area per lipid, box dimensions, hydration
  and pose over time. Extend equilibration if the box or bilayer still drifts.
  See :doc:`equilibration_profiles` for the other staged restraints.
* Read each window's actual topology, ``mdin-template``, ``disang.rest`` and
  collective-variable (集体变量) input. Both thermodynamic and softcore masks
  must identify the intended ligand copies. Protein Cartesian and receptor
  center-of-mass (质心) production restraints must be zero. Only the two
  dummy atoms have a Cartesian tether. Check the six Boresch site restraints,
  the three-dimensional distance tether from dummy atom 2 to the bulk
  ligand's first atom, finite initial separations and the absence of ion
  exclusion walls. Recheck the executed controls in each production log.

Run the engineering pilot at λ = 0, 0.5 and 1 once these checks pass. Resume
the same run ID with the same inputs so production uses the inspected system. The example uses 2 fs,
298.15 K, Monte Carlo pressure coupling and 10,000 production steps (20 ps)
per window. It disables Monte Carlo water moves and replica exchange
(副本交换) to qualify ordinary single-window propagation first.

.. code-block:: bash

   ./submit.sh pilot

Read the final step, temperature, potential, derivative with respect to λ,
and cross-state energies in every window's native output. Verify that the
cross-state samples form a finite three-state matrix. Check for numerical
errors, velocity-limit warnings, membrane collapse or ligand contact with a
periodic image. Exercise one restart from a saved segment and verify time,
velocities and cell continuity. Preserve input hashes, runtime versions, job
IDs, logs, trajectories and restart files. Qualify replica exchange and any
production water-move settings separately before scaling up.

3. Diagnose a large energy difference (排查能量偏差)
----------------------------------------------------

First replay the archived coordinates. Verify the system archive and image
against their supplied SHA-256 checksums (校验和). From the repository directory
``examples/adrb2_sdr/replay/``, export ``IMAGE`` as the
absolute path of the verified SIF image and use an empty ``replay/`` directory.

.. code-block:: bash

   sha256sum -c adrb2-g1i-sdr-amber.tar.gz.sha256
   mkdir replay
   tar -xzf adrb2-g1i-sdr-amber.tar.gz -C replay
   system=replay/adrb2-g1i-sdr/system
   apptainer exec --cleanenv "$IMAGE" python project_endpoint.py \
       "$system/full.prmtop" "$system/full.inpcrd" g1i replay/projected
   apptainer exec --cleanenv "$IMAGE" python compare_energy.py \
       replay/projected/bulk/physical.prmtop replay/projected/bulk/physical.rst7 \
       replay/energy.json --alpha 0.30768 --mesh 96 96 135

The archived bulk replay gave −322,793.4572 kcal/mol in SANDER and
−322,805.5662 in OpenMM. For a fresh comparison, use exactly the same
coordinates, force field (力场), periodic cell, 9 Å cutoff, particle-mesh
Ewald (PME，粒子网格埃瓦尔德求和) settings, bond constraints and external
restraint settings in each engine. The recorded checks used flexible bonds
and omitted external restraints. Compare site and bulk physical projections,
then subtract the inactive ligand's internal-energy difference when comparing
the two-copy az_mdrun transfer potential with the projected Amber transfer.
The residual was below 0.009 kcal/mol on three geometries. Physical endpoint
RMS force differences were 0.00247–0.00254 kcal/mol/Å. These are regression
references on matched inputs. A new box has its own potential-energy baseline.
If the replay fails, check units, topology/coordinate order, dummy overlap,
PME parameters and restraint energies before interpreting a binding result.

4. Decide what to sample next (后续采样与结果判读)
--------------------------------------------------

* **SDR binding.** Once the GPU pilot and restart pass, run the full λ ladder
  with independent replicas. Check neighbor overlap, retained sample sizes,
  split-trajectory agreement and between-replica variability. Add windows at
  poorly connected λ intervals and extend sampling where slow modes dominate.
  Report the signed transfer and 1 M standard-state restraint release
  (标准态解除约束) alongside the total absolute binding free energy
  (ABFE，绝对结合自由能). Keep the three pilot windows out of the production estimate.
* **Historical comparison.** Archived G1I at 310 K was effectively neutral and
  sampled with a receptor COM restraint. Its signed terms were −28.34418 and
  +12.94775 kcal/mol, giving −15.39644 ± 1.07301 kcal/mol. The retained halves
  differed by 4.4002 kcal/mol and the minimum adjacent overlap was 0.02694.
  The old CAU fixture has zero of 24 production energy logs and only the raw
  release term (−12.85844 kcal/mol). A matched new G1I/CAU comparison needs
  documented ligand charge states, common temperature and matching production
  restraints. Report raw energies and ordering. With enough ligands, report
  the slope for calculated versus experimental energies and ligand-specific
  residuals, identifying any held-out ligands (留出配体).
* **Charged double decoupling (DD，双解耦).** Try a soluble charged ligand first.
  In ``uno_dd`` with ``rocklin_correction: "no"``, inspect
  ``co_alchemical_ion.json`` in both legs. Verify opposite charge, unchanged
  physical endpoint net charge within each leg, identical selected-ion tether
  centers across λ and ion–solute separation in trajectories. For a soluble
  TIP3P comparison, use separate run IDs for the Rocklin finite-size
  correction (有限尺寸校正), evaluate each leg in its own box, and apply bound
  minus solvent. A membrane Rocklin request must fail. Traditional ``dd``
  with Rocklin off has an uncompensated charge change. Its solvent production
  samples the free ligand by default. Use ``legacy_all_atoms`` only to reproduce
  the historical restrained solvent ensemble. See :doc:`configuration`.
* **Differential protocols.** Component ``d`` measures pose-restrained transfer.
  For separated topology (SepTop，分离拓扑) ``x``, verify all four ligand copies
  and the sign convention ΔΔG(ALT−REF) = ΔGx + release_REF − release_ALT,
  with signed releases. Historical windows that transformed unintended atoms
  need new sampling.
