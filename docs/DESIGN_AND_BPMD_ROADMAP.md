# Downstream Sequence Design, ColabDesign Interoperability & Post-MD BPMD Pose Validation

Once **Steps 1–5** of `Rosetta-ncAA-MD-Streamlit` produce QM/RESP-parameterized ncAA/linker libraries (`.params`, `PDB_ROTAMERS`, `_amber.prepin`, `_amber.frcmod`), docked & `FlexPepDock`-refined macrocycle–protein complexes, and explicit-solvent TIP3P OpenMM topologies (`complex.prmtop`, `complex.inpcrd`, `complex_box.pdb`), three high-impact downstream workflows unlock immediately:

1. **De Novo ncAA Sequence Design in PyRosetta** (`PackRotamersMover` / `FastDesign`)
2. **Bidirectional Interoperability with ColabDesign / AfDesign / RFdiffusion / BindCraft**
3. **Binding Pose Metadynamics (BPMD)** via **OpenBPMD** & **Pablo R. Arantes' Making-it-Rain / Cloud-Bind** to distinguish true docked poses from false positives

---

## 1. De Novo Sequence Design with Parameterized ncAAs in PyRosetta

Every residue parameterized in Step 1 writes a PyRosetta-compatible `.params` file **with an attached `PDB_ROTAMERS` multi-conformer library** (plus optional `MakeRotLib` integration). That means PyRosetta's packer and design protocols can sample both canonical amino acids and your custom ncAAs at user-specified positions on a macrocycle backbone.

### Minimal Resfile-Driven ncAA Design Pattern

Suppose you want to hold a docked cyclic peptide backbone (chain `P`) in its target binding pocket (chain `A`), preserve your tetrazole turn linker (`X02`) at position 2, and redesign position 9 to choose among canonical aromatics plus your Step 1 ncAAs `X03` (4-Fluoro-L-Phe) and `3YM` (3-Methoxy-L-Tyr):

```text
# design_ncaa.resfile
NATRO
start
9 P PIKAA FWY NC X03 NC 3YM
5 P PIKAA VILMFW NC X01
```

Run `FastDesign` (preserving the cyclic peptide head-to-tail `DeclareBond` and `atom_pair_constraint` terms):

```python
import pyrosetta
from pyrosetta import rosetta

pyrosetta.init(
    "-extra_res_fa params/ncaa/3YM/3YM.params "
    "-extra_res_fa path/to/X01.params "
    "-extra_res_fa path/to/X02.params "
    "-extra_res_fa path/to/X03.params "
    "-ex1 -ex2 -use_input_sc"
)

pose = pyrosetta.pose_from_pdb("step4_flexpepdock_best.pdb")
sfxn = pyrosetta.get_fa_scorefxn()
sfxn.set_weight(rosetta.core.scoring.atom_pair_constraint, 1.0)

tf = rosetta.core.pack.task.TaskFactory()
tf.push_back(rosetta.core.pack.task.operation.InitializeFromCommandline())
tf.push_back(rosetta.core.pack.task.operation.ReadResfile("design_ncaa.resfile"))

mm = rosetta.core.kinematics.MoveMap()
mm.set_bb(False)
mm.set_chi(True)
# Optional: allow peptide chain P backbone flexibility during FastDesign
for i in range(1, pose.total_residue() + 1):
    if pose.pdb_info().chain(i) == "P":
        mm.set_bb(i, True)

fd = rosetta.protocols.denovo_design.movers.FastDesign(sfxn, 3)
fd.set_task_factory(tf)
fd.set_movemap(mm)
fd.apply(pose)
pose.dump_pdb("designed_ncaa_complex.pdb")
```

> **Tip for Virtual Screening / Affinity Maturation:** Parameterize a focused medicinal-chemistry panel of 10–30 ncAA analogs (e.g., *para*-F/Cl/Br/CF₃/OMe-Phe, cyclohexyl-Ala, β-branched aliphatics) **once** in Step 1, load all `.params` simultaneously via `-extra_res_fa`, and score `ddG` (`InterfaceAnalyzerMover`) across every variant in minutes before committing GPU hours to Step 5 explicit-solvent MD + BPMD.

---

## 2. Interoperability with ColabDesign / AfDesign / RFdiffusion / BindCraft

Modern AI peptide-design engines (**[ColabDesign / AfDesign](https://github.com/sokrypton/ColabDesign)**, **RFdiffusion**, **BindCraft**, **ProteinMPNN**) excel at generating de novo cyclic peptide backbones conditioned on a target protein's hotspot residues — **but natively speak only the 20 canonical L-amino acids**. `Rosetta-ncAA-MD-Streamlit` is the exact physics-based bridge that takes canonical AI designs into medicinal-chemistry ncAA space (and feeds equilibrated structures back into AI sequence optimization).

```text
  [ColabDesign / AfDesign (cyclic offset)]
      │  Generates de novo canonical cyclic peptide–receptor complexes
      │  (ranked by iPTM / pLDDT / PAE)
      ▼
  [Rosetta-ncAA-MD-Streamlit: Steps 1–4]
      │  • Step 1: One-time QM+RESP for ncAAs & non-α linkers (e.g. tetrazole mimic)
      │  • Step 2/4: Graft ncAAs & D-AAs onto hotspots / turn mimics + FlexPepDock
      ▼
  [Rosetta-ncAA-MD-Streamlit: Step 5]
      │  • Canonical ff14SB + GAFF2 + TIP3P explicit-solvent OpenMM MD
      ▼
  [OpenBPMD / Making-it-Rain / Cloud-Bind]
      │  • 10 × 10 ns Metadynamics → PoseScore, PersScore, CompScore
      ▼
  [High-Confidence Candidate Macrocycle for Synthesis]
```

### Workflow A — ColabDesign → Rosetta-ncAA-MD-Streamlit (Recommended Primary Flow)

1. **Generate Canonical Cyclic Binders in ColabDesign:**
   - Launch the official **ColabDesign** notebooks directly:
     - **Cyclic Peptide Structure Prediction & Design (*Rettie et al.*):** [`af_cyc_design.ipynb`](https://github.com/sokrypton/ColabDesign/blob/main/af/examples/af_cyc_design.ipynb) ([Open in Google Colab](https://colab.research.google.com/github/sokrypton/ColabDesign/blob/main/af/examples/af_cyc_design.ipynb))
     - **Peptide Binder Design (*Ovchinnikov Lab*):** [`peptide_binder_design.ipynb`](https://github.com/sokrypton/ColabDesign/blob/main/af/examples/peptide_binder_design.ipynb) ([Open in Google Colab](https://colab.research.google.com/github/sokrypton/ColabDesign/blob/main/af/examples/peptide_binder_design.ipynb))
   - Run AfDesign binder hallucination with cyclic peptide relative positional encoding (`add_cyclic_offset(offset_type=2)`) targeting your receptor hotspot residues (e.g. kinase hinge or PPI groove).
   - Filter top candidates by `i_pae < 10`, `plddt > 0.80`, and clean N→C head-to-tail closure geometry.
2. **Graft ncAAs / D-AAs / Heterocyclic Linkers in `Rosetta-ncAA-MD-Streamlit`:**
   - Load the ColabDesign complex PDB directly into **Step 4 (`FlexPepDock`)** (skipping global blind docking in Step 3 since AfDesign already placed the peptide in the binding site!), OR extract the cyclic peptide sequence and substitute key positions with Step 1 QM/RESP-parameterized ncAAs:
     - Replace `PHE`/`TYR` buried anchors → halogenated/substituted `4-F-Phe`, `4-Cl-Phe`, `3YM`
     - Replace cis-amide `PRO` turns → `DPRO` or the Zabrocki 1,5-disubstituted tetrazole cis-amide mimic (`X02`)
     - Replace flexible aliphatic `LEU`/`MET` → `L-Norleucine` (`X01`) or `Cyclohexylalanine` (`XCH`)
   - Run **Step 4 (`FlexPepDock` Refine)** to relax the protein–ncAA interface and re-score `I_sc` / `reweighted_sc`.
3. **Validate in Explicit Solvent (Step 5):**
   - Run Step 5 TIP3P OpenMM MD to check whether the ncAA-substituted macrocycle retains its bound conformation, H-bond network, and low heavy-atom RMSD in explicit water.

### Workflow B — Rosetta-ncAA-MD-Streamlit → ColabDesign / ProteinMPNN (Iterative Redesign)

If you already have a docked ncAA macrocycle from Steps 3–5 and want to optimize the **non-hotspot canonical positions** (for solubility, macrocycle pre-organization, or extra H-bonds):

1. Export the Step 4/5 equilibrated complex PDB (`complex_md_final.pdb`).
2. Map each ncAA residue to its closest steric canonical proxy (`4-F-Phe → PHE`, `3YM → TYR`, `Nle → LEU`, `DPRO → PRO`) strictly for the canonical AI input PDB, and **fix (`fix_pos`) those ncAA hotspot indices** in ProteinMPNN / ColabDesign so only the remaining canonical positions are redesigned.
3. Re-introduce the exact QM/RESP ncAAs at the fixed positions in `Rosetta-ncAA-MD-Streamlit`, re-refine with **Step 4 (`FlexPepDock`)**, and compare against the parent in **Step 5 MD + BPMD**.

---

## 3. Post-Step-5 Pose Confidence Validation: Binding Pose Metadynamics (BPMD)

### Why Run BPMD After Step 4/5?

Even after high-resolution `FlexPepDock` refinement and a 10–50 ns unbiased MD trajectory, a docked macrocycle pose can remain **kinetically trapped** in a shallow local minimum (giving a deceptively flat unbiased RMSD). **Binding Pose Metadynamics (BPMD)** — introduced by *Clark et al. (JCTC 2016)* and open-sourced in OpenMM by **[OpenBPMD](https://github.com/Gervasiolab/OpenBPMD)** (*Lukauskis et al., JCIM 2022*) and integrated into Google Colab workflows by **Pablo R. Arantes** (**[Making-it-Rain](https://github.com/pablo-arantes/making-it-rain)** & **[Cloud-Bind](https://github.com/pablo-arantes/Cloud-Bind)**, as well as [`quantaosun/Dock-MD-BPMD`](https://github.com/quantaosun/Dock-MD-BPMD)) — applies a gentle, time-dependent metadynamics bias along the ligand/peptide heavy-atom RMSD collective variable (CV) across **10 independent 10 ns replicas**:

- **True binding mode:** Resists the metadynamics hills → low average CV RMSD (`PoseScore`) and high retention of native receptor–peptide hydrogen bonds (`PersScore`).
- **False-positive / decoy pose:** Rapidly pushed out of the pocket → high `PoseScore` (> 3–4 Å) and collapsed `PersScore` (< 0.3).
- **Composite Metric:**
  $$\text{CompScore} = \text{PoseScore} - 5 \times \text{PersScore}$$
  Lower (more negative) `CompScore` indicates higher binding-pose confidence.

### Seamless File Handoff from Step 5 to OpenBPMD / Making-it-Rain / Cloud-Bind

Because Step 5 builds a **standard AMBER topology** (`ff14SB` + `gaff2` + `TIP3P` + Na⁺/Cl⁻) and runs in **OpenMM**, you do **not** need to re-parameterize the ncAAs or rebuild the solvated box for BPMD! Hand off these exact Step 5 output files:

| Step 5 Artifact | Role in OpenBPMD / Cloud-Bind / Making-it-Rain |
| :--- | :--- |
| `complex.prmtop` | Complete AMBER parameter/topology (protein `ff14SB` + ncAA/linker `GAFF2`/RESP + `TIP3P` + ions) |
| `complex.inpcrd` | Equilibrated periodic box coordinates (or final frame from `complex_md_final.pdb`) |
| `complex_box.pdb` | Reference starting coordinates for native H-bond (`PersScore`) & heavy-atom RMSD CV selection |
| `complex_md_final.pdb` | Post-equilibration frame to seed the 10 independent BPMD replicas |

### Important Peptide-Specific Adaptation for BPMD

Standard OpenBPMD selects a single small-molecule residue by 3-letter `lig_resname` (e.g. `LIG`). For a **multi-residue macrocyclic peptide** (e.g., chain `P`, residues `N_rec+1 .. N_rec+N_pep` containing canonical AAs + `X01`/`X02`/`X03`):

1. **Collective Variable (CV) Atom Selection:** Instead of selecting a single `resname LIG`, select the **macrocycle backbone heavy atoms (`N`, `CA`, `C`, `O`) plus key buried anchor sidechain heavy atoms (or all peptide non-hydrogen atoms)** as the OpenMM `RMSDForce` CV group, aligned on binding-pocket receptor `CA` atoms within 5–6 Å of the peptide.
2. **Preserve Cyclic Topology:** Because `complex.prmtop` already contains the covalent head-to-tail peptide bond and every QM/RESP ncAA/linker template from Step 1, OpenMM's `AmberPrmtopFile` loads all bonded, dihedral, and electrostatic terms automatically with zero extra `.frcmod` steps.
3. **Hill Height & Replica Count:** For macrocycles (higher MW and more conformational degrees of freedom than small molecules), keep the OpenBPMD default **10 replicas × 10 ns** (hill height `0.3 kcal/mol` ≈ `1.255 kJ/mol`, width `0.02 nm`, deposition every `1 ps`) as a baseline, and compare the **top 2–3 distinct clusters** from Step 3/4 side-by-side by `CompScore` rather than relying on a single pose's absolute value.

### Example OpenMM / OpenBPMD Integration Snippet

```python
# Load Step 5 outputs directly into OpenMM for peptide-adapted BPMD
import openmm as mm
import openmm.app as app
import openmm.unit as unit
from openmm.app import Metadynamics, BiasVariable

prmtop = app.AmberPrmtopFile("step5_md/complex.prmtop")
inpcrd = app.AmberInpcrdFile("step5_md/complex.inpcrd")
ref_pdb = app.PDBFile("step5_md/complex_md_final.pdb")

system = prmtop.createSystem(
    nonbondedMethod=app.PME,
    nonbondedCutoff=1.0 * unit.nanometer,
    constraints=app.HBonds,
    hydrogenMass=4.0 * unit.amu,  # HMR allows 4 fs timestep as in OpenBPMD
)

# Select all macrocycle heavy atoms (assuming peptide is the second protein chain / chain index 1)
chains = list(prmtop.topology.chains())
peptide_heavy_idx = [
    atom.index
    for atom in chains[1].atoms()
    if atom.element is not None and atom.element.symbol != "H"
]

# Define RMSD CV against equilibrated Step 5 bound pose
rmsd_cv = mm.RMSDForce(ref_pdb.positions, peptide_heavy_idx)
cv_force = mm.CustomCVForce("rmsd")
cv_force.addCollectiveVariable("rmsd", rmsd_cv)

bias_var = BiasVariable(cv_force, 0.0, 1.0, 0.02, False)  # 0–10 Å, sigma = 0.2 Å
meta = Metadynamics(
    system,
    [bias_var],
    300.0 * unit.kelvin,
    biasFactor=4.0,
    height=1.255 * unit.kilojoule_per_mole,  # ~0.3 kcal/mol
    frequency=250,                           # every 1 ps at 4 fs dt
    saveFrequency=2500,
    biasDir="bpmd_replica_01",
)
```

> **Further Reading & Ready-to-Run Colab Notebooks:**
> - **OpenBPMD:** <https://github.com/Gervasiolab/OpenBPMD> (*Lukauskis et al., JCIM 2022*)
> - **Making-it-Rain (Pablo R. Arantes):** <https://github.com/pablo-arantes/making-it-rain> (*Arantes et al., JCIM 2021*)
> - **Cloud-Bind (Pablo R. Arantes):** <https://github.com/pablo-arantes/Cloud-Bind>
> - **Dock-MD-BPMD:** <https://github.com/quantaosun/Dock-MD-BPMD>
> - **ColabDesign (Sergey Ovchinnikov):** <https://github.com/sokrypton/ColabDesign>
