Staged Amber equilibration
==========================

The optional equilibration profile (平衡化方案) runs before conventional
molecular dynamics (MD，分子动力学) or preparation of the individual
absolute binding free energy (ABFE，绝对结合自由能) legs. Existing YAML files
select the historical ``batter`` profile. To select the soluble schedule,
set the following field under ``fe_sim``, including for ``protocol: md``.

.. code-block:: yaml

   fe_sim:
     equilibration_profile: az_mdrun

For a membrane prepared with BATTER, use ``az_mdrun_amber_membrane``.
The schedules adapt the staged MD protocol in az_mdrun v1.0.6 to Amber.
The time step (时间步长) is capped at the smaller of ``fe_sim.dt`` and 0.002 ps,
then adjusted down if needed for an integer number of steps per 100 ps.
The four stages add 1.3 ns in solution or 2.3 ns in a membrane before
the independent ``fe_sim.eq_steps`` sampling budget.

.. list-table:: Restraints during system preparation (体系平衡化约束)
   :header-rows: 1
   :widths: 17 18 18 31 16

   * - Stage
     - Solution (ps)
     - Membrane (ps)
     - Restrained atoms
     - Amber weight (kcal/mol/Å²)
   * - Minimization
     - —
     - —
     - Solute heavy atoms (溶质重原子)
     - 5
   * - NVT (恒容恒温)
     - 100
     - 100
     - Solute heavy atoms
     - 5
   * - First NPT (恒压恒温)
     - 200
     - 200
     - Protein Cα and ligand heavy atoms
     - 2.5
   * - Second NPT
     - 500
     - 1000
     - Protein Cα and ligand heavy atoms
     - 1
   * - Final NPT
     - 500
     - 1000
     - Protein Cα only
     - 0.25

Amber uses :math:`w\,d^2` for Cartesian restraints (笛卡尔位置约束).
These weights give the same local harmonic energy as
:math:`\tfrac12 k d^2` with force constants 10, 5, 2 and 0.5
kcal/mol/Å². The minimizations reference the prepared coordinates and allow
bonds to hydrogen to relax. The dynamics stages constrain these bonds
with SHAKE (键长约束算法). All
four dynamics stages read the same post-minimization coordinate file.
New preparations require a final root-mean-square gradient (均方根梯度) of
at most 10 kJ/mol/nm (0.239006 kcal/mol/Å) before heating. Each minimizer
pass allows up to 5000 cycles. The runner records the measured energy,
gradient, maximum gradient component and its atom in
``mini2.complete.json``. A ring repair (环穿透修复) triggers another
minimization and geometry check before heating.

Amber's native Monte Carlo barostat (蒙特卡洛恒压器) can rescale the
Cartesian reference coordinates during volume moves. This differs from
the fixed laboratory-frame centers in az_mdrun. The profiles specify
isotropic pressure in solution and semi-isotropic pressure (半各向同性压力)
with zero surface tension in membranes. ``fe_sim.barostat`` continues to
govern downstream simulations.

Membrane forces
---------------

The NVT stage holds each phospholipid phosphorus and cholesterol head oxygen
along the membrane normal (膜法线) with :math:`k=1000` kJ/mol/nm². Lateral
motion remains free. This stage requires an Amber executable with PLUMED
support and a loadable PLUMED kernel (内核). BATTER uses the
``libplumedKernel`` installed under the active Python environment's
``lib`` directory. Set ``PLUMED_KERNEL`` to select a different installation.
AmberTools SANDER was exercised with PLUMED 2.9.2 and 2.10.2.

The membrane variant releases the head restraints before the first
pressure-coupled stage. The native Amber Monte Carlo volume acceptance
uses the internal Amber potential. The tested interface applies the
external PLUMED forces outside that energy evaluation. The az_mdrun
membrane schedule retains head restraints at 400 and 40 kJ/mol/nm² in
the first two NPT stages. BATTER rejects the soluble profile name on
membrane systems so this difference is an explicit choice.

Native Amber dihedral restraints (二面角约束) hold glycerol stereochemistry
and cis acyl-chain double bonds through minimization, NVT and the first two
NPT stages. Sphingomyelin (鞘磷脂) retains its force-field trans sphingosine
double bond (鞘氨醇反式双键). The harmonic force constants for the staged
dihedral restraints are 1000, 1000, 400 and
200 kJ/mol/rad². They are released in final NPT. The generated
``equilibration-profile.json`` lists the topology atom indices, target
dihedrals, physical durations, time step and Amber input checksums.

Restarts and production
-----------------------

Use a new run ID (运行标识) to compare profiles after sampling starts. Each
completed dynamics stage records the preceding and resulting Amber restart
checksums. Resuming verifies the endpoint time, atom count, velocities and
periodic cell (周期晶胞) before continuing. The final stage writes the restart
used by the existing BATTER workflow. Stage-specific solute and lipid
forces end there. Binding restraints (结合约束), per-leg alchemical seed
preparation and explicitly configured production restraints retain their
own BATTER settings.
