Native membrane preparation (原生膜系统准备)
===========================================

BATTER can assemble a hydrated bilayer (水合脂质双层) around a receptor with AmberTools
and Packmol. Supply a receptor PDB in the same coordinate frame as any docked
ligand poses (对接配体姿势). For an oriented structure, the membrane normal (膜法线)
must lie along z and the bilayer midplane must be at z = 0. The following example
builds an oriented, ligand-free system (无配体体系).

.. code-block:: yaml

   protocol: md
   backend: local
   create:
     system_name: oriented_receptor
     protein_input: receptor.pdb
     protein_align: name CA
     ligand_paths: {"None": "None"}
     receptor_prep:
       chains: [A]
       altloc: highest_occupancy
       repair: amber
     membrane_build:
       orientation: input
       lower_leaflet: {POPC: 1}
       upper_leaflet: {POPC: 1, POPE: 1}
       lateral_padding: 15
       water_padding: 15
       seed: 12345
     lipid_ff: lipid21
     water_model: TIP3P
   run:
     output_folder: prepared
     dry_run: true
   fe_sim:
     eq_steps: 10000
     equilibration_profile: az_mdrun_amber_membrane

Run ``batter run run.yaml``. The dry run (试运行) stages the inputs up to the
first simulation submission. For a bound receptor, replace the apo entry with
``ligand_paths: {LIG: pose.sdf}``. Packing reserves space for the supplied
poses. Specify ``lipids`` to apply the same recipe to both leaflets, or use the
two leaflet settings above. Values are relative mole ratios (摩尔比).
``orientation: ppm`` and ``orientation: memembed`` request a computed orientation.
Padding is in ångströms. For crowded starting structures,
``area_per_lipid_scale`` multiplies the initial area per lipid (单脂初始面积)
used by AmberTools to estimate the number of lipids. The default is 1.0.
A larger value packs fewer lipids in a box of the same size. Compare the
realized leaflet counts and monitor area per lipid during pressure equilibration. The Amber box stage applies the configured water and ion
model to produce the simulation topology (模拟拓扑).

The execution's ``all-ligands/membrane-build/membrane.json`` records the packing
result. Inspect the observed composition, periodic box (周期性盒子), and closest
contacts together with the final topology. ``all-ligands/receptor-preparation/``
holds the prepared PDB, atom mapping (原子映射), and receptor decisions.
See :doc:`receptor_preparation` for site overrides and explicit connectivity.
The membrane equilibration schedule (膜平衡方案) releases the lipid-head restraint
after constant-volume heating. See :doc:`equilibration_profiles` for stage
durations, force constants and pressure coupling.

For an externally prepared membrane, use ``create.system_input`` with its
coordinates. ``create.membrane_build`` selects a new assembly. Use a fresh run
ID after changing a ligand pose, receptor, leaflet recipe or equilibration profile.
