<p align="center">
  <img src="docs/assets/hero_banner.png" alt="Rosetta-ncAA-MD-Streamlit — Hybrid QM/RESP Macrocycle Parameterization, PyRosetta Docking & Explicit-Solvent OpenMM MD" width="100%" />
</p>

<h1 align="center">🧬 Rosetta-ncAA-MD-Streamlit</h1>

<p align="center">
  <strong>End-to-End Non-Canonical Amino Acid (ncAA) &amp; Macrocyclic Peptide Workbench</strong><br/>
  Whole-Peptide SMILES &amp; 2D Ketcher · One-Time Psi4 QM + PyRESP · PyRosetta Cyclic Closure, Docking &amp; FlexPepDock · Explicit TIP3P OpenMM MD
</p>

<p align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white" alt="Python 3.12" /></a>
  <a href="https://streamlit.io/"><img src="https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit" /></a>
  <a href="https://www.pyrosetta.org/"><img src="https://img.shields.io/badge/Structure-PyRosetta-86198F" alt="PyRosetta" /></a>
  <a href="https://psicode.org/"><img src="https://img.shields.io/badge/QM-Psi4-BE185D" alt="Psi4" /></a>
  <a href="https://ambermd.org/AmberTools.php"><img src="https://img.shields.io/badge/Force%20Field-AmberTools%20ff14SB%2BGAFF2-7E22CE" alt="AmberTools" /></a>
  <a href="https://openmm.org/"><img src="https://img.shields.io/badge/MD-OpenMM%20TIP3P-1D4ED8" alt="OpenMM" /></a>
  <a href="https://www.rdkit.org/"><img src="https://img.shields.io/badge/Cheminformatics-RDKit-0F766E" alt="RDKit" /></a>
  <a href="https://lifescience.opensource.epam.com/ketcher/"><img src="https://img.shields.io/badge/2D%20Sketcher-EPAM%20Ketcher-0D9488" alt="EPAM Ketcher" /></a>
</p>

---

## Table of Contents

1. [How to Use & Deploy to Streamlit Community Cloud](#1-how-to-use--deploy-to-streamlit-community-cloud)
2. [Design Philosophy & 5-Step Pipeline](#2-design-philosophy--5-step-pipeline)
3. [Public Showcase: Tetrazole-Linker Macrocycle](#3-public-showcase-tetrazole-linker-macrocycle)
4. [5-Step Jupyter Notebooks & Coordinated External Workflows](#4-5-step-jupyter-notebooks--coordinated-external-workflows)
5. [Downstream Sequence Design & Pose-Confidence BPMD](#5-downstream-sequence-design--pose-confidence-bpmd)
6. [Agents Used in Code Development](#6-agents-used-in-code-development)
7. [References & Software Attributions](#7-references--software-attributions)

---

## 1. How to Use & Deploy to Streamlit Community Cloud

### Quickstart A — Deploy `app.py` on Streamlit Community Cloud (Recommended Web UI)

1. **Fork or clone** this repository to your GitHub account.
2. Go to **[share.streamlit.io](https://share.streamlit.io)** and click **Create app → Deploy a public app from GitHub**.
3. Fill in the deployment settings:
   - **Repository:** `<your-github-user>/Rosetta-ncAA-MD-Streamlit`
   - **Branch:** `main`
   - **Main file path:** `app.py`
   - **Advanced settings → Python version:** **`3.12`** *(dependencies are preconfigured in `requirements.txt` + `packages.txt`)*
4. Click **Deploy!** — within ~2 minutes your web workbench is live.
   - **Out of the box (Cloud RDKit Mode):** Whole-peptide SMILES auto-decomposition, 2D EPAM Ketcher sketching, preflight checks, 3D capped preview, and conformer generation run immediately in the browser.
   - **Full QM + PyRosetta + OpenMM MD (Split Compute Mode):** Because Streamlit Cloud is `pip`-only (cannot install conda PyRosetta/Psi4/AmberTools), connect your local Mac/Linux workstation in **two terminals**:
     ```bash
     # Terminal 1 — Start local PyRosetta/Psi4/OpenMM compute worker (copy the printed token)
     bash cloud_local_split/01_start_worker.sh

     # Terminal 2 — Open HTTPS tunnel (use --loop to auto-reopen if free Pinggy rotates after 60 min)
     bash cloud_local_split/02_start_tunnel_pinggy.sh 8765 --loop
     ```
     Verify `curl -i https://<printed-url>/health` returns `200 OK`, then paste the **Worker URL** and **Bearer Token** into the **Remote Compute Backend** sidebar in Streamlit Cloud. *(Never commit tokens or live URLs. For a permanent zero-timeout URL, use free **[Tailscale Funnel](https://tailscale.com)** `tailscale funnel 8765` or a **Named Cloudflare Tunnel** — full guide in [`cloud_local_split/guide/README.md`](cloud_local_split/guide/README.md).)*

<img width="2996" height="1702" alt="image" src="https://github.com/user-attachments/assets/3dc9585f-d1e3-4897-96ac-83ebce99be44" />

<details>
<summary><strong>💻 Quickstart B — Local Installation (macOS Apple Silicon &amp; Ubuntu Linux)</strong></summary>

```bash
git clone https://github.com/quantaosun/Rosetta-ncAA-MD-Streamlit.git
cd Rosetta-ncAA-MD-Streamlit

# 1. Core PyRosetta + RDKit + AmberTools + OpenMM + Streamlit environment
bash scripts/setup.sh                              # macOS arm64 / Linux (uses conda, not mamba)
conda env create -f environments/ncaa-qm.yml       # Dedicated Psi4 QM env (or install_ubuntu.sh on Linux)

# 2. Rosetta source (molfile_to_params_polymer.py) & Wijesiri & Brown prototype helpers
mkdir -p "$HOME/rosetta/src" "$HOME/rosetta/work/ncaa"
git clone --depth 1 https://github.com/RosettaCommons/rosetta.git "$HOME/rosetta/src"
git clone https://github.com/brown-laboratory/ncaa_workflow.git "$HOME/rosetta/work/ncaa/ncaa_workflow"

# 3. Launch locally (GUI or JupyterLab)
conda activate rosetta
streamlit run app.py                               # http://localhost:8501
# OR: jupyter lab notebooks/01_step1_parameterize_ncaa.ipynb
```

> Manual conda recipe, Apple Silicon `DYLD_LIBRARY_PATH` hooks, and troubleshooting: [`docs/portability.md`](docs/portability.md).

</details>

<details>
<summary><strong>⚖️ Rosetta / PyRosetta Licensing Notice (Read Before Installing)</strong></summary>

- **PyRosetta** and **Rosetta** are **NOT** distributed in this repository and are copyright **Rosetta Commons / University of Washington**.
- **Academic & Non-Profit Research:** Free after registering at [pyrosetta.org](https://www.pyrosetta.org) / [els2.comotion.uw.edu](https://els2.comotion.uw.edu).
- **Commercial Use:** Requires a commercial license from UW CoMotion (`license@uw.edu`).
- **Personal / Unaffiliated Use:** Verify license eligibility directly with UW CoMotion / Rosetta Commons before downloading or running PyRosetta/Rosetta binaries.
- Wrapper code in this repository is MIT-licensed ([`LICENSE`](LICENSE)); upstream engines (Psi4, AmberTools, OpenMM, RDKit, EPAM Ketcher, Streamlit) retain their own licenses.

</details>

<details>
<summary><strong>📁 Repository Layout &amp; Running Tests</strong></summary>

```text
Rosetta-ncAA-MD-Streamlit/
├── app.py                              # 5-step Streamlit GUI (CHARMM-GUI monitor, Ketcher 2D, 3Dmol)
├── AGENTS.md                           # Non-negotiable structure-integrity rules
├── requirements.txt / packages.txt     # Streamlit Community Cloud dependencies
├── cloud_local_split/                  # Two-terminal worker + Pinggy tunnel scripts & guide
├── docs/                               # Assets, ColabDesign/BPMD roadmap, portability & QM docs
├── environments/ & binder/             # Conda specs (macOS & Linux) + MyBinder config
├── notebooks/                          # Numbered 01–05 step notebooks + PyRosettaNotebooks ncAA workflow
├── params/ncaa/3YM/                    # Pre-validated QM/RESP benchmark (Wijesiri & Brown 2025)
├── scripts/                            # setup.sh + ncaa/ pipeline, docking, FlexPepDock, OpenMM MD
└── tests/                              # Unit tests (no proprietary SMILES; verifies tetrazole macrocycle)
```

```bash
conda activate rosetta
python -m unittest discover -s tests -v
```

</details>

---

## 2. Design Philosophy & 5-Step Pipeline

> **Why Hybrid `ff14SB + GAFF2` + Modular QM/RESP Instead of Treating the Whole Macrocycle as One GAFF Ligand?**
> Parameterizing an entire cyclic peptide as a single monolithic small molecule with `GAFF`/`GAFF2` gives up the peptide-specific backbone (`φ/ψ`) and side-chain (`χ`) torsional calibration of macromolecular force fields like AMBER **`ff14SB`**. It also forces a tradeoff on electrostatics: fast **AM1-BCC** charges are conformation-dependent on flexible macrocycles and less consistent with `ff14SB`'s HF/6-31G* RESP + `TIP3P` receptor electrostatics, while whole-macrocycle *ab initio* **QM/RESP** on 120–180 atoms is computationally prohibitive, prone to buried-atom ill-conditioning, and must be redone from scratch whenever a single residue is mutated.
>
> Instead, **Rosetta-ncAA-MD-Streamlit** follows the modular hybrid strategy of *Wijesiri & Brown (2025)*: keep canonical L/D amino acids and the target receptor protein on validated protein force fields (Rosetta `ref2015` + AMBER **`ff14SB`**), and run capped `Ace–X–NMe` multi-conformer **Psi4 QM + PyRESP** **once per novel ncAA or non-α backbone linker** — producing reusable, 100% atom- and charge-matched parameters for both **PyRosetta** (`.params` + `PDB_ROTAMERS`) and **AMBER/OpenMM** (`_amber.prepin` + `_amber.frcmod` + `ff14SB + GAFF2` + explicit `TIP3P` water).

```mermaid
flowchart LR
    A["Step 1: Parameterize<br/>Whole-Peptide SMILES / Ketcher<br/>Ace-X-NMe → Psi4 QM → PyRESP"] --> B["Step 2: Build & Close<br/>PyRosetta Linear / Cyclic<br/>SimpleCycpep + FastRelax"]
    B --> C["Step 3: Rigid Docking<br/>PyRosetta DockingProtocol<br/>Global or Site-Defined Pocket"]
    C --> D["Step 4: Refinement<br/>PyRosetta FlexPepDock<br/>High-Res / Prepack / Ab-Initio"]
    D --> E["Step 5: Explicit MD<br/>AmberTools tleap (ff14SB+GAFF2)<br/>OpenMM TIP3P PME + NPT"]
    E -.-> F["Downstream: Design & BPMD<br/>FastDesign / ColabDesign<br/>OpenBPMD · Making-it-Rain"]
```

- **Strict Structure Integrity ([`AGENTS.md`](AGENTS.md)):** *A drug macrocycle's structure must never be modified or truncated; if any part cannot be parameterized/built yet, the pipeline blocks and explains why.*
- **Residue-Agnostic & Fail-Closed:** Supports arbitrary L/D α-ncAAs (neutral, charged, halogenated, $Z > 36$ via auto `def2-SVP`, boron, protecting-group removal) and **non-α backbone linkers** (`NON_ALPHA_LINKER`), verified by exact charge balance, Rosetta/AMBER atom parity, zero-error `tleap`, and PyRosetta round-trip.
- **Built-In UX Safeguards:** Zero-flash CHARMM-GUI-style live monitor, per-step Stop buttons, active-job UI/navigation lock, persistent cross-step SMILES memory, and **automatic SMILES-matched QM+RESP cache reuse**.

> [!WARNING]
> **Psi4 QM Compute Time:** Step 1 runs real *ab initio* `HF/3-21G` optimization + `HF/6-31G*` ESP on multiple conformers (~15–45 min on a laptop CPU for standard 30–40 atom α-ncAAs; **3–6+ hours** for large 55–70+ atom non-α heterocyclic linkers). This is a **one-time** run per unique monomer — once finished, Step 1 auto-detects and reuses cached results by canonical SMILES. To test Steps 2–5 immediately without QM, load the pre-validated **`3YM`** benchmark (`params/ncaa/3YM/`).

---

## 3. Public Showcase: Tetrazole-Linker Macrocycle

Preloaded in [`app.py`](app.py) and [`tests/test_ncaa_pipeline.py`](tests/test_ncaa_pipeline.py) as a **100% public, non-proprietary 9-residue macrocycle** (`80/80` heavy atoms conserved):

<p align="center">
  <img src="docs/assets/tetrazole_macrocycle_decomposition.png" alt="RDKit Step 1 Whole-Peptide Auto-Decomposition of Public Tetrazole-Linker Macrocycle" width="96%" />
</p>

- **Sequence:** `cyclo(X01-X02-GLY-GLY-VAL-TYR-DPRO-TRP-X03)`
  - `X01` — **L-Norleucine** (`CCCC[C@H](N)C(=O)O`, `ALPHA_AA`)
  - `X02` — **1,5-Disubstituted Tetrazole cis-Amide Mimic Linker** (`NCCc1nnnn1CCC(=O)O`, `NON_ALPHA_LINKER`; **Zabrocki et al., *J. Am. Chem. Soc.* 1988, 110(17), 5875–5880**)
  - `X03` — **4-Fluoro-L-Phenylalanine** (`N[C@@H](Cc1ccc(F)cc1)C(=O)O`, `ALPHA_AA`)
  - Built-in Rosetta **`DPRO`** + canonical `GLY`, `VAL`, `TYR`, `TRP`
- **Pre-Validated Benchmark:** [`params/ncaa/3YM/`](params/ncaa/3YM/) (3-methoxy-L-tyrosine from *Wijesiri & Brown 2025*) lets you run Steps 2–5 immediately.

<p align="center">
  <img src="params/ncaa/3YM/rhf_energies.png" alt="Multi-conformer Psi4 RHF energy profile for benchmark ncAA 3YM" width="62%" />
</p>

---

## 4. 5-Step Jupyter Notebooks & Coordinated External Workflows

| Phase | Notebook / External Tool | Input → Output | Launch / Source |
| :--- | :--- | :--- | :--- |
| **Pre-Step (AI Design)** | **ColabDesign — Cyclic Peptide Design** *(Rettie et al.)* | Target pocket / length → de novo canonical cyclic peptide backbone & complex PDB | [GitHub](https://github.com/sokrypton/ColabDesign/blob/main/af/examples/af_cyc_design.ipynb) · [Colab](https://colab.research.google.com/github/sokrypton/ColabDesign/blob/main/af/examples/af_cyc_design.ipynb) |
| **Pre-Step (Binder Design)** | **ColabDesign — Peptide Binder Design** *(Ovchinnikov Lab)* | Target receptor PDB + hotspots → ranked canonical peptide–receptor complexes | [GitHub](https://github.com/sokrypton/ColabDesign/blob/main/af/examples/peptide_binder_design.ipynb) · [Colab](https://colab.research.google.com/github/sokrypton/ColabDesign/blob/main/af/examples/peptide_binder_design.ipynb) |
| **Step 1** | **ncAA & Linker Parameterization (QM + RESP)** | Whole-peptide SMILES / Ketcher → `Ace-X-NMe` → Psi4 + PyRESP → `.params` + AMBER `.prepin`/`.frcmod` | [`01_step1_parameterize_ncaa.ipynb`](notebooks/01_step1_parameterize_ncaa.ipynb) |
| **Step 2** | **Peptide Build & Cyclic Closure** | Sequence + Step 1 `.params` → closed macrocycle PDB + `FastRelax` | [`02_step2_build_close_peptide.ipynb`](notebooks/02_step2_build_close_peptide.ipynb) |
| **Step 3** | **Protein–Peptide Rigid-Body Docking** | Receptor PDB + Step 2 peptide → Global or Site-Defined Pocket docked complexes | [`03_step3_rigid_body_docking.ipynb`](notebooks/03_step3_rigid_body_docking.ipynb) |
| **Step 4** | **FlexPepDock Refinement** | Step 3 (or ColabDesign + ncAA-grafted) complex → high-res refined complex PDB | [`04_step4_flexpepdock_refinement.ipynb`](notebooks/04_step4_flexpepdock_refinement.ipynb) |
| **Step 5** | **Explicit-Solvent TIP3P OpenMM MD** | Step 4 complex + Step 1 AMBER templates → `complex.prmtop`, `complex.inpcrd`, `complex_md_final.pdb` | [`05_step5_explicit_tip3p_openmm_md.ipynb`](notebooks/05_step5_explicit_tip3p_openmm_md.ipynb) |
| **Post-Step 5 (BPMD)** | **OpenBPMD · Making-it-Rain · Cloud-Bind** | Step 5 AMBER files → 10 × 10 ns biased OpenMM replicas → `PoseScore` / `PersScore` / `CompScore` | [OpenBPMD](https://github.com/Gervasiolab/OpenBPMD) · [Making-it-Rain](https://github.com/pablo-arantes/making-it-rain) · [Cloud-Bind](https://github.com/pablo-arantes/Cloud-Bind) |

---

## 5. Downstream Sequence Design & Pose-Confidence BPMD

See **[`docs/DESIGN_AND_BPMD_ROADMAP.md`](docs/DESIGN_AND_BPMD_ROADMAP.md)** for full code snippets covering:

1. **De Novo ncAA Sequence Design in PyRosetta:** Plug Step 1 `.params` + `PDB_ROTAMERS` directly into `PackRotamersMover` / `FastDesign` resfiles (`NC <TAG>`, `PIKAA`) to screen ncAA panels in situ on the docked complex.
2. **ColabDesign Interoperability:** Generate canonical cyclic peptide binders with **ColabDesign** (`add_cyclic_offset`) → graft Step 1 QM/RESP ncAAs & tetrazole linkers onto hotspots in Steps 2–4 (`FlexPepDock`) → validate in Step 5 MD (and feed equilibrated structures back with fixed ncAA hotspots for canonical scaffold redesign).
3. **Post-Step-5 Binding Pose Metadynamics (BPMD):** Hand off Step 5's `complex.prmtop`, `complex.inpcrd`, and `complex_md_final.pdb` directly into **OpenBPMD** and **Pablo R. Arantes' Making-it-Rain / Cloud-Bind** to score true vs. false-positive docked poses via `CompScore = PoseScore - 5 × PersScore`.

---

## 6. Agents Used in Code Development

<details>
<summary><strong>🤖 Transparency Note: AI-Assisted Development (Antigravity + Gemini Neon) &amp; Lessons Learned</strong></summary>

- This repository was developed with coding, debugging, testing, and documentation assistance from **Google Antigravity** powered by **Gemini Neon** (alongside earlier cross-auditing of the parameterization pipeline).
- **Important Real-World Lesson on Scientific Guardrails:**
  - Parameterizing a **non-α heterocyclic backbone linker** inside a cyclic peptide macrocycle proved challenging because standard α–α amide SMARTS cleavage and Rosetta's `molfile_to_params_polymer.py` assume canonical α-amino acid backbones.
  - During debugging, **Gemini Neon initially suggested omitting/dropping the unrecognized linker block (`BLK1`) so Step 2 would run without error — which the author immediately rejected**.
  - That human-in-the-loop rejection directly established the project's inviolable guardrail in [`AGENTS.md`](AGENTS.md): *"A drug macrocycle's structure must never be modified or truncated; if any part cannot be parameterized/built yet, the pipeline must block and explain why, never simulate a different molecule."*
  - Enforcing that constraint led to building the general **non-α backbone linker builder** ([`scripts/ncaa/non_alpha_linker_builder.py`](scripts/ncaa/non_alpha_linker_builder.py)) preserving **100% of macrocycle heavy atoms** with zero silent modification.

</details>

---

## 7. References & Software Attributions

- **Hybrid ncAA QM + RESP Parameterization:** Wijesiri, N. & Brown, B. P. (2025), *Parameterizing Non-Canonical Amino Acids for Cyclic Peptide Simulations* ([`brown-laboratory/ncaa_workflow`](https://github.com/brown-laboratory/ncaa_workflow)).
- **Whole-Peptide SMILES Auto-Decomposition:** Adapted from **Pep2MARS** ([`jhliTCB/pep2MARS_auto_md_param`](https://github.com/jhliTCB/pep2MARS_auto_md_param)) in [`scripts/ncaa/peptide_smiles_parser.py`](scripts/ncaa/peptide_smiles_parser.py).
- **1,5-Disubstituted Tetrazole cis-Amide Mimic Linker:** Zabrocki, J. et al. (1988), *J. Am. Chem. Soc.* **110**(17), 5875–5880.
- **Psi4:** Smith, D. G. A. et al. (2020), *J. Chem. Phys.* **152**, 184108 (<https://psicode.org>).
- **PyRosetta & Rosetta (`ref2015`, `RosettaDock`, `FlexPepDock`, `SimpleCycpepPredict`):** Chaudhury et al. (2010), *Bioinformatics* **26**, 689–691; Alford et al. (2017), *JCTC* **13**, 3031–3048; Gray et al. (2003), *J. Mol. Biol.* **331**, 281–299; Raveh et al. (2010), *Proteins* **78**, 2029–2040; Bhardwaj et al. (2016), *Nature* **538**, 329–335; [`RosettaCommons/PyRosetta.notebooks`](https://github.com/RosettaCommons/PyRosetta.notebooks).
- **AmberTools (`tleap`, `antechamber`, `parmchk2`, `PyRESP`, `ff14SB`, `GAFF2`, `TIP3P`):** Case et al. (2023), *JCIM* **63**, 6183–6191 (<https://ambermd.org/AmberTools.php>); Maier et al. (2015), *JCTC* **11**, 3696–3713; Wang et al. (2004), *JCC* **25**, 1157–1174; Zhao et al. (2022), *JCIM* **62**, 5066–5076; Jorgensen et al. (1983), *J. Chem. Phys.* **79**, 926–935.
- **OpenMM & Explicit-Solvent Protocol:** Eastman et al. (2024), *J. Phys. Chem. B* **128**, 109–116 (<https://openmm.org>); Step 5 protocol adapted from [`quantaosun/Ambertools-OpenMM-MD`](https://github.com/quantaosun/Ambertools-OpenMM-MD).
- **Cheminformatics, Web UI & Tunneling:** [RDKit](https://www.rdkit.org), Open Babel (O'Boyle et al. 2011, *J. Cheminform.* **3**, 33), [ParmEd](https://github.com/ParmEd/ParmEd), [EPAM Ketcher](https://lifescience.opensource.epam.com/ketcher/) & `streamlit-ketcher`, `3Dmol.js`/`py3Dmol` (Rego & Koes 2015, *Bioinformatics* **31**, 1322–1324), [Streamlit](https://streamlit.io) & [Streamlit Community Cloud](https://streamlit.io/cloud), [Pinggy](https://pinggy.io), JupyterLab & MyBinder.
- **Downstream Design & BPMD:** [`sokrypton/ColabDesign`](https://github.com/sokrypton/ColabDesign) (Rettie et al.); Clark et al. (2016), *JCTC* **12**, 2990–2998; Lukauskis et al. (2022), *JCIM* **62**, 6209–6216 ([`Gervasiolab/OpenBPMD`](https://github.com/Gervasiolab/OpenBPMD)); Arantes et al. (2021), *JCIM* **61**, 4852–4856 ([`pablo-arantes/making-it-rain`](https://github.com/pablo-arantes/making-it-rain), [`pablo-arantes/Cloud-Bind`](https://github.com/pablo-arantes/Cloud-Bind), [`quantaosun/Dock-MD-BPMD`](https://github.com/quantaosun/Dock-MD-BPMD)).
