Native receptor preparation (原生受体制备)
==========================================

BATTER can prepare standard Protein Data Bank (PDB，蛋白质数据库) coordinates
in the deposited coordinate frame (原始坐标系). The standalone command writes
the receptor and its provenance (来源记录) together.

.. code-block:: bash

   batter prepare-receptor receptor.pdb --out prepared-receptor --config prep.yaml

An empty configuration selects model 1 and all chains. Protein protonation
states (质子化状态) are retained where the input specifies them. A generic HIS
with an explicit HD1 or HE2 hydrogen is assigned the corresponding Amber
tautomer (互变异构体). Without either hydrogen, the configurable
``histidine_default`` selects HIE by default.

This policy selects a chain, completes missing heavy atoms (重原子) with
AmberTools, and requests PROPKA side-chain ionization predictions (侧链电离预测)
at pH 7.4. The override assigns a neutral histidine tautomer at author site
A:57.

.. code-block:: yaml

   chains: ["A"]
   model: 1
   altloc: highest_occupancy
   gaps: error
   repair: amber
   receptor_ff: protein.ff14SB
   protonation: propka
   ph: 7.4
   overrides:
     - {chain: A, resid: 57, icode: "", state: HID}

Alternate conformers (替代构象) require an explicit policy. With
``highest_occupancy``, BATTER keeps shared atoms and a single label per
residue using mean deposited occupancy (占有率), breaking ties alphabetically.
The report records the alternatives and selected label. Alternate residue
identities at a single site require a curated input.

Native repair uses AmberTools ``tleap`` force-field templates (力场模板)
and keeps deposited heavy-atom coordinates fixed. It requires an observed
N–Cα–C backbone. Missing loops require a separately modeled receptor.
Within a continuous source chain, a peptide C–N separation greater than
2.5 Å requires either a corrected structure or ``gaps: split``.
Splitting introduces separate chain termini (链末端), with charged termini
in standard Amber unless caps were supplied. Author numbering jumps can
occur across a continuous peptide bond.

``protonation: propka`` requires the PROPKA Python package and an explicit
``ph``. Predictions cover retained protein side chains. Unsupported predicted
ionization states stop preparation. Site overrides use the author chain,
residue number and insertion code (插入码). Hydrogen placement (氢原子放置)
for the chosen state uses ``tleap``. The ligand keeps its independently
chosen chemical state. With ``repair: none``, standalone selection records
unresolved heavy atoms for inspection. Provide a complete structure or
select ``repair: amber`` before molecular dynamics (MD，分子动力学).

The output directory contains three artifacts.

* ``receptor.pdb`` stores selected coordinates, accepted residue names,
  declared connectivity and newly constructed atoms.
* ``atom_map.json`` maps prepared atom serials to source atom serials and
  identifies removed and newly constructed atoms (原子映射).
* ``preparation.json`` records checksums (校验和), pKₐ predictions,
  residue states, disulfide bonds (二硫键), peptide breaks, missing atoms
  and retained nonprotein residues. Repeated commands can reuse matching
  output after checking its recorded hashes.

To use the same policy within a BATTER run, put these keys under
``create.receptor_prep``. Use ``create.receptor_ff`` for the matching
protein force field. Structural water (结构水) and supported monatomic
sodium, potassium and chloride ions are retained. The assembled Amber
topology (拓扑) is checked for receptor state and disulfide preservation.
The initial solvated topology also checks each retained solvent or ion
position after superposing the deposited backbone. A standalone receptor
may retain cofactors (辅因子) for inspection. The full workflow lists
unsupported sites when it lacks an Amber parameterization path.
Non-disulfide covalent attachments require a separately parameterized
workflow. ``remove_resnames`` explicitly drops named residues.

See :doc:`native_membrane` for membrane construction (膜系统构建).

With native membrane construction and no receptor-preparation policy,
BATTER inspects the supplied receptor before packing. Unsupported retained
components are reported by chain and residue. Supply a separate ligand
pose (配体姿势) through the ligand input. Retained receptor waters and
supported ions are checked in the initial Amber topology in either mode.


Protein secondary structure (蛋白质二级结构) is assigned with DSSP
(Define Secondary Structure of Proteins，蛋白质二级结构判定). An incomplete
amino acid keeps its sequence position. Terminal caps (末端封端基团)
are excluded from C-alpha anchor and center-of-mass (质心) selections.
Amber restraint masks (约束选择掩码) use the receptor residue numbers in
``protein_renum.txt``. Older assignments containing unassigned methylamide
cap positions can be mapped using the same table.
