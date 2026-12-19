<p align="center">
  <img src="docs/assets/hero_banner.png" alt="Rosetta-ncAA-MD-Streamlit — Hybrid QM/RESP Macrocycle Parameterization, PyRosetta Docking & Explicit-Solvent OpenMM MD" width="100%" />
</p>

<h1 align="center">🧬 Rosetta-ncAA-MD-Streamlit</h1>

<p align="center">
  <strong>End-to-End Non-Canonical Amino Acid (ncAA) &amp; Macrocyclic Peptide Workbench</strong><br/>
  Whole-Peptide SMILES &amp; 2D Ketcher Sketching · One-Time Psi4 QM + PyRESP · PyRosetta Cyclic Closure, Docking &amp; FlexPepDock · Explicit TIP3P OpenMM MD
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

- [Design Philosophy: Hybrid `ff14SB + GAFF2` + One-Time QM/RESP](#design-philosophy-hybrid-ff14sb--gaff2--one-time-qmresp)
- [Core Architecture & 5-Step Pipeline](#core-architecture--5-step-pipeline)
- [Public Showcase: Whole-Peptide Auto-Decomposition & Tetrazole Linker](#public-showcase-whole-peptide-auto-decomposition--tetrazole-linker)
- [5-Step Jupyter Notebook Suite & Coordinated External Workflows](#5-step-jupyter-notebook-suite--coordinated-external-workflows)
- [Downstream Sequence Design, ColabDesign & Pose-Confidence BPMD](#downstream-sequence-design-colabdesign--pose-confidence-bpmd)
- [How to Use (Collapsible Setup, Licensing & Cloud Split Guide)](#how-to-use-collapsible-setup-licensing--cloud-split-guide)
- [Agents Used in Code Development (Collapsible)](#agents-used-in-code-development)
- [References & Software Attributions](#references--software-attributions)

---

## Design Philosophy: Hybrid `ff14SB + GAFF2` + One-Time QM/RESP

> **Why Hybrid `ff14SB + GAFF2` + Modular QM/RESP Instead of Treating the Whole Macrocycle as One GAFF Ligand?**
> Parameterizing an entire cyclic peptide as a single monolithic small molecule with `GAFF`/`GAFF2` gives up the peptide-specific backbone (`φ/ψ`) and side-chain (`χ`) torsional calibration of macromolecular force fields like AMBER **`ff14SB`**. It also forces a tradeoff on electrostatics: fast **AM1-BCC** charges are conformation-dependent on flexible macrocycles and less consistent with `ff14SB`'s HF/6-31G* RESP + `TIP3P` receptor electrostatics, while whole-macrocycle *ab initio* **QM/RESP** on 120–180 atoms is computationally prohibitive, prone to buried-atom ill-conditioning, and must be redone from scratch whenever a single residue is mutated.
>
> Instead, **Rosetta-ncAA-MD-Streamlit** follows the modular hybrid strategy of *Wijesiri & Brown (2025)*: keep canonical L/D amino acids and the target receptor protein on validated protein force fields (Rosetta `ref2015` + AMBER **`ff14SB`**), and run capped `Ace–X–NMe` multi-conformer **Psi4 QM + PyRESP** **once per novel ncAA or non-α backbone linker** — producing reusable, 100% atom- and charge-matched parameters for both **PyRosetta** (`.params` + `PDB_ROTAMERS`) and **AMBER/OpenMM** (`_amber.prepin` + `_amber.frcmod` + `ff14SB + GAFF2` + explicit `TIP3P` water).

### Non-Negotiable Structure Integrity Rule

> **A drug macrocycle's structure must never be modified or truncated; if any part cannot be parameterized/built yet, the pipeline must block and explain why, never simulate a different molecule.** (see [`AGENTS.md`](AGENTS.md))

---

## Core Architecture & 5-Step Pipeline

```mermaid
flowchart LR
    A["Step 1: Parameterize<br/>Whole-Peptide SMILES / Ketcher<br/>Ace-X-NMe → Psi4 QM → PyRESP"] --> B["Step 2: Build & Close<br/>PyRosetta Linear / Cyclic<br/>SimpleCycpep + FastRelax"]
    B --> C["Step 3: Rigid Docking<br/>PyRosetta DockingProtocol<br/>Global or Site-Defined Pocket"]
    C --> D["Step 4: Refinement<br/>PyRosetta FlexPepDock<br/>High-Res / Prepack / Ab-Initio"]
    D --> E["Step 5: Explicit MD<br/>AmberTools tleap (ff14SB+GAFF2)<br/>OpenMM TIP3P PME + NPT"]
    E -.-> F["Downstream: Design & BPMD<br/>FastDesign / ColabDesign<br/>OpenBPMD · Making-it-Rain"]
```

- **100% Residue-Agnostic:** Supports arbitrary L/D α-ncAAs (neutral, cationic, anionic, halogenated, heavy elements $Z > 36$ via auto `def2-SVP`, boron, protecting-group removal) and **non-α backbone linkers** (`NON_ALPHA_LINKER`, e.g., heterocyclic cis-amide mimics).
- **Fail-Closed Validation:** Every parameterized residue must pass exact integer charge balance, Rosetta/AMBER atom-set parity, zero-error `tleap` assembly, and PyRosetta tripeptide round-trip before downstream steps unlock.
- **Safe Interactive UX:** Zero-flash CHARMM-GUI-style `@st.fragment` progress monitor, per-step Stop buttons, **active-job UI/navigation lock** (prevents accidental clicks mid-QM), **persistent cross-step input memory** (keeps your cyclic peptide SMILES across Steps 1–5), and seamless tunnel reconnect if a free Pinggy URL expires after 60 minutes.

> [!WARNING]
> **Psi4 QM Compute Time Notice:** Step 1 performs real *ab initio* quantum-chemistry geometry optimizations (`HF/3-21G`) and electrostatic potential grids (`HF/6-31G*` or `def2-SVP`) on multiple conformers of each capped `Ace–X–NMe` monomer. Because Hartree–Fock scales steeply with atom count ($\sim O(N^3\text{–}N^4)$), expect **~15–45 minutes** on a laptop CPU for a standard 30–40 atom α-ncAA (5–10 conformers) and **several hours (3–6+ h)** for large **55–70+ atom non-α heterocyclic linkers**.
> - **Tip 1:** To test Steps 2–5 immediately without waiting for QM, activate the pre-validated **`3YM`** benchmark library (`params/ncaa/3YM/`).
> - **Tip 2:** Remember that Step 1 is a **one-time** calculation per novel monomer — once parameterized, reuse the `.params` and `_amber.prepin` across unlimited peptides, docking runs, and MD simulations. For large linkers, use a multi-core Linux workstation or reduce conformer count to 5–6.

---

## Public Showcase: Whole-Peptide Auto-Decomposition & Tetrazole Linker

To let anyone test multi-ncAA + non-α backbone linker parameterization immediately without proprietary structures, the workbench ships with a **100% public, literature-grounded 9-residue macrocycle** (`80/80` heavy atoms conserved) preloaded in [`app.py`](app.py) and [`tests/test_ncaa_pipeline.py`](tests/test_ncaa_pipeline.py):

<p align="center">
  <img src="docs/assets/tetrazole_macrocycle_decomposition.png" alt="RDKit Step 1 Whole-Peptide Auto-Decomposition of Public Tetrazole-Linker Macrocycle" width="96%" />
</p>

- **Sequence:** `cyclo(X01-X02-GLY-GLY-VAL-TYR-DPRO-TRP-X03)` *(public synthetic benchmark macrocycle constructed to test α-ncAAs + D-AA + heterocyclic non-α backbone linker together with zero proprietary IP)*
- **Auto-Detected Novel Monomers & Literature Provenance:**
  - `X01` — **L-Norleucine** (`CCCC[C@H](N)C(=O)O`, `ALPHA_AA`; classic oxidation-resistant methionine isostere)
  - `X02` — **1,5-Disubstituted Tetrazole cis-Amide Mimic Linker** (`NCCc1nnnn1CCC(=O)O`, `NON_ALPHA_LINKER`; **Zabrocki, J. et al., *J. Am. Chem. Soc.* 1988, 110(17), 5875–5880**; *J. Am. Chem. Soc.* 1992, 114, 7180)
  - `X03` — **4-Fluoro-L-Phenylalanine** (`N[C@@H](Cc1ccc(F)cc1)C(=O)O`, `ALPHA_AA`; canonical fluorinated aromatic medicinal-chemistry probe)
  - Built-in Rosetta **`DPRO`** + canonical `GLY`, `VAL`, `TYR`, `TRP`
- **SMILES:**
  ```text
  CCCC[C@@H]1NC(=O)[C@H](Cc2ccc(F)cc2)NC(=O)[C@H](Cc2c[nH]c3ccccc23)NC(=O)[C@H]2CCCN2C(=O)[C@H](Cc2ccc(O)cc2)NC(=O)[C@H](C(C)C)NC(=O)CNC(=O)CNC(=O)CCn2nnnc2CCNC1=O
  ```
- **Pre-Validated QM/RESP Benchmark Included:** [`params/ncaa/3YM/`](params/ncaa/3YM/) (**3-methoxy-L-tyrosine** & benchmark sequence `cyclo(3YM-ASN-PRO-ALA-GLY)` from **Wijesiri & Brown, 2025**, [`brown-laboratory/ncaa_workflow`](https://github.com/brown-laboratory/ncaa_workflow)) lets you run Steps 2–5 immediately without waiting for QM.

<p align="center">
  <img src="params/ncaa/3YM/rhf_energies.png" alt="Multi-conformer Psi4 RHF energy profile for benchmark ncAA 3YM" width="68%" />
</p>

---

## 5-Step Jupyter Notebook Suite & Coordinated External Workflows

Every step runs interactively in the **Streamlit Workbench** ([`app.py`](app.py)), via standalone **CLI scripts** (`scripts/ncaa/`), or inside **5 numbered Jupyter / Binder notebooks** designed to interoperate seamlessly with upstream **ColabDesign** and downstream **OpenBPMD / Making-it-Rain / Cloud-Bind**:

| Phase | Notebook / External Tool | Input → Output | Launch / Source |
| :--- | :--- | :--- | :--- |
| **Pre-Step (Optional AI Design)** | **ColabDesign — Cyclic Peptide Design** *(Rettie et al.)* | Target pocket / length → de novo canonical cyclic peptide backbone & complex PDB | [GitHub](https://github.com/sokrypton/ColabDesign/blob/main/af/examples/af_cyc_design.ipynb) · [Open in Colab](https://colab.research.google.com/github/sokrypton/ColabDesign/blob/main/af/examples/af_cyc_design.ipynb) |
| **Pre-Step (Optional Binder Design)** | **ColabDesign — Peptide Binder Design** *(Ovchinnikov Lab)* | Target receptor PDB + hotspots → ranked canonical peptide–receptor complex PDBs | [GitHub](https://github.com/sokrypton/ColabDesign/blob/main/af/examples/peptide_binder_design.ipynb) · [Open in Colab](https://colab.research.google.com/github/sokrypton/ColabDesign/blob/main/af/examples/peptide_binder_design.ipynb) |
| **Step 1** | **ncAA & Linker Parameterization (One-Time QM + RESP)** | Whole-peptide SMILES / Ketcher → `Ace-X-NMe` → **Psi4** opt + ESP → **PyRESP** → `.params` + `PDB_ROTAMERS` + `_amber.prepin`/`.frcmod` *(Wijesiri & Brown 2025; Pep2MARS)* | [`notebooks/01_step1_parameterize_ncaa.ipynb`](notebooks/01_step1_parameterize_ncaa.ipynb) |
| **Step 2** | **Peptide Build & Cyclic Closure** | Sequence + Step 1 `.params` → closed macrocycle PDB + `FastRelax` + PDB round-trip verification (**PyRosetta** `SimpleCycpepPredict` / `DeclareBond`) | [`notebooks/02_step2_build_close_peptide.ipynb`](notebooks/02_step2_build_close_peptide.ipynb) |
| **Step 3** | **Protein–Peptide Rigid-Body Docking** | Receptor PDB + Step 2 peptide → docked complex PDBs (**PyRosetta** `DockingProtocol` / `DockMCMProtocol`, Global & Site-Defined Pocket modes) | [`notebooks/03_step3_rigid_body_docking.ipynb`](notebooks/03_step3_rigid_body_docking.ipynb) |
| **Step 4** | **High-Resolution Peptide Refinement** | Step 3 (or ColabDesign + ncAA-grafted) complex → refined complex PDB (**PyRosetta** `FlexPepDockProtocol`: `Refine`, `Prepack`, `Ab-Initio`) | [`notebooks/04_step4_flexpepdock_refinement.ipynb`](notebooks/04_step4_flexpepdock_refinement.ipynb) |
| **Step 5** | **Explicit-Solvent TIP3P OpenMM MD** | Step 4 complex + Step 1 AMBER templates → `complex.prmtop`, `complex.inpcrd`, `complex_md_final.pdb` (**AmberTools** `ff14SB` + `gaff2` + `TIP3P` → **OpenMM** PME/NPT) | [`notebooks/05_step5_explicit_tip3p_openmm_md.ipynb`](notebooks/05_step5_explicit_tip3p_openmm_md.ipynb) |
| **Post-Step 5 (Pose Confidence)** | **OpenBPMD · Making-it-Rain · Cloud-Bind** | Step 5 `complex.prmtop` + `complex.inpcrd` + `complex_md_final.pdb` → 10 × 10 ns biased OpenMM replicas → `PoseScore` / `PersScore` / `CompScore` | [OpenBPMD](https://github.com/Gervasiolab/OpenBPMD) · [Making-it-Rain](https://github.com/pablo-arantes/making-it-rain) · [Cloud-Bind](https://github.com/pablo-arantes/Cloud-Bind) |

---

## Downstream Sequence Design, ColabDesign & Pose-Confidence BPMD

See **[`docs/DESIGN_AND_BPMD_ROADMAP.md`](docs/DESIGN_AND_BPMD_ROADMAP.md)** for complete scripts and integration guides covering:

1. **De Novo ncAA Sequence Design in PyRosetta:** Feed Step 1 `.params` + `PDB_ROTAMERS` directly into `PackRotamersMover` / `FastDesign` resfiles (`NC <TAG>`, `PIKAA`) to design macrocycle binding sites or screen focused medicinal-chemistry ncAA panels in situ.
2. **Bidirectional ColabDesign / AfDesign / ProteinMPNN Interoperability:** Generate canonical cyclic peptide backbones with **ColabDesign** (`add_cyclic_offset`) → graft QM/RESP ncAAs & tetrazole/non-α linkers in Steps 2–4 (`FlexPepDock`) → validate in Step 5 explicit-solvent MD; or export equilibrated complexes back to ProteinMPNN/ColabDesign with fixed ncAA hotspots.
3. **Post-Step-5 Binding Pose Metadynamics (BPMD):** Hand off Step 5's canonical AMBER files (`complex.prmtop`, `complex.inpcrd`, `complex_md_final.pdb`) directly into OpenMM-based **OpenBPMD** and **Pablo R. Arantes' Making-it-Rain / Cloud-Bind** (`10 × 10 ns` biased replicas along the macrocycle heavy-atom RMSD CV, ranked by `CompScore = PoseScore - 5 × PersScore`) to separate true binders from kinetically trapped false positives.

---

## How to Use (Collapsible Setup, Licensing & Cloud Split Guide)

<details>
<summary><strong>⚖️ 1. Licensing &amp; Rosetta / PyRosetta Legal Notice (Read Before Installing)</strong></summary>

- **PyRosetta** and **Rosetta** are **NOT** distributed in this repository and are copyright **Rosetta Commons / University of Washington**.
- **Academic & Non-Profit Research:** Free to download and use after registering for an academic/non-profit license through Rosetta Commons / UW CoMotion ([pyrosetta.org](https://www.pyrosetta.org) / [els2.comotion.uw.edu](https://els2.comotion.uw.edu)).
- **Commercial Use:** Requires purchasing a commercial license from University of Washington CoMotion (`license@uw.edu`).
- **Personal / Unaffiliated Use:** Rosetta Commons licenses distinguish academic/non-profit institutions from commercial and unaffiliated users. If you are using this outside an academic/non-profit institution, **verify your license eligibility directly with UW CoMotion / Rosetta Commons** before downloading or executing PyRosetta or Rosetta binaries.
- **Other Third-Party Engines:** Psi4 (LGPL-3.0), AmberTools (GPL/LGPL/BSD components), OpenMM (MIT/LGPL), RDKit (BSD-3-Clause), EPAM Ketcher (Apache-2.0), and Streamlit (Apache-2.0) retain their respective upstream licenses.

</details>

<details>
<summary><strong>💻 2. Local Environment Setup (macOS Apple Silicon &amp; Ubuntu Linux)</strong></summary>

Because **PyRosetta**, **Psi4**, **AmberTools**, and **OpenMM** ship as compiled conda packages (not pure `pip` wheels), full computation runs locally on macOS (`osx-arm64`) or Linux (`linux-64`).

### Clone & Build the Two Conda Environments (`rosetta` + `ncaa-qm`)

```bash
git clone https://github.com/quantaosun/Rosetta-ncAA-MD-Streamlit.git
cd Rosetta-ncAA-MD-Streamlit

# Option A — Automated setup (uses conda, not mamba, on macOS arm64; see docs/portability.md)
bash scripts/setup.sh
conda env create -f environments/ncaa-qm.yml          # macOS Apple Silicon
# OR on Ubuntu/Linux:
# bash scripts/ncaa/install_ubuntu.sh
```

**Option B — Manual Conda Recipe (`osx-arm64` or `linux-64`):**

```bash
conda create -n rosetta -c conda-forge -c https://conda.rosettacommons.org \
    python=3.12 pyrosetta rdkit openbabel ambertools openmm parmed \
    py3dmol streamlit pandas numpy scipy matplotlib jupyterlab ipykernel -y

conda activate rosetta
pip install streamlit-ketcher>=0.0.1

conda env create -f environments/ncaa-qm.yml          # macOS arm64
# conda env create -f environments/ncaa-qm-linux.yml  # Linux x86_64
```

### Rosetta Source Tree & Prototype Helper (`molfile_to_params_polymer.py`)

```bash
mkdir -p "$HOME/rosetta/src" "$HOME/rosetta/work/ncaa"
git clone --depth 1 https://github.com/RosettaCommons/rosetta.git "$HOME/rosetta/src"
git clone https://github.com/brown-laboratory/ncaa_workflow.git "$HOME/rosetta/work/ncaa/ncaa_workflow"
```

### Launch Locally (Streamlit GUI or JupyterLab)

```bash
conda activate rosetta
streamlit run app.py                                   # Interactive 5-step GUI at http://localhost:8501
# OR run the 5 numbered notebooks:
jupyter lab notebooks/01_step1_parameterize_ncaa.ipynb
```

> Platform troubleshooting & Apple Silicon dylib notes: [`docs/portability.md`](docs/portability.md) and [`docs/ncaa-parameterization.md`](docs/ncaa-parameterization.md).

</details>

<details>
<summary><strong>🌐 3. Serving on Streamlit Community Cloud + Split Local Compute Worker (with Timeout Fix)</strong></summary>

Streamlit Community Cloud provides a free `pip`-only Python 3.12 frontend (cannot install conda-only PyRosetta/Psi4/AmberTools directly). Use **Split Compute Mode** to host a public web UI while running real QM, PyRosetta, FlexPepDock, and OpenMM jobs on your local Mac/Linux workstation:

1. **Deploy Frontend on Streamlit Community Cloud:**
   - Connect your fork on [share.streamlit.io](https://share.streamlit.io) with main file `app.py` and **Python 3.12** (`requirements.txt` + `packages.txt` are preconfigured).
2. **Start Your Local Compute Worker (Two Terminals):**
   - **Terminal 1 (Worker API on `127.0.0.1:8765`):**
     ```bash
     bash cloud_local_split/01_start_worker.sh
     ```
     Copy the randomly generated `NCAA_WORKER_TOKEN` printed in Terminal 1 (**never commit it!**).
   - **Terminal 2 (HTTPS Tunnel via Pinggy on SSH port 443):**
     ```bash
     bash cloud_local_split/02_start_tunnel_pinggy.sh 8765 --loop
     ```
     Verify `curl -i https://<printed-url>/health` returns `200 OK`, then paste the URL and token into the **Remote Compute Backend** sidebar in Streamlit Cloud.
3. **Handling the 60-Minute Free Pinggy Timeout (Zero Lost Work):**
   - Free Pinggy tunnels expire after ~60 min and rotate URLs, **but Terminal 1 (`compute_server.py`) never stops running your QM/MD job**.
   - With `--loop`, Terminal 2 automatically prints a fresh URL — simply paste the new URL into the Streamlit sidebar and click **🔌 Test / Refresh Worker** to reconnect to the **same running `job_id`**.
   - **Permanent Zero-Timeout Alternatives:** Use **[Tailscale Funnel](https://tailscale.com)** (`tailscale funnel 8765`, free fixed `https://<machine>.ts.net` URL) or a **Named Cloudflare Tunnel** (free with a Cloudflare account + domain).

> Full guide & troubleshooting: [`cloud_local_split/guide/README.md`](cloud_local_split/guide/README.md). Never commit tokens, `.streamlit/secrets.toml`, or live tunnel URLs.

</details>

<details>
<summary><strong>📁 4. Repository Layout &amp; Running the Test Suite</strong></summary>

```text
Rosetta-ncAA-MD-Streamlit/
├── app.py                              # 5-step Streamlit GUI (CHARMM-GUI monitor, Ketcher 2D, 3Dmol)
├── AGENTS.md                           # Non-negotiable structure-integrity & engineering rules
├── requirements.txt / packages.txt     # Streamlit Community Cloud dependencies
├── .streamlit/config.toml              # Soft Light Magenta workbench theme
├── cloud_local_split/                  # Two-terminal worker + Pinggy tunnel scripts & guide
├── docs/
│   ├── assets/                         # Cover visual & RDKit macrocycle decomposition figure
│   ├── DESIGN_AND_BPMD_ROADMAP.md      # Sequence design, ColabDesign & OpenBPMD/Making-it-Rain handoff
│   ├── ncaa-parameterization.md        # Technical QM/RESP + Rosetta/AMBER parameterization reference
│   ├── portability.md                  # Apple Silicon & Linux conda/Rosetta installation notes
│   ├── pymol-mover.md                  # Optional live PyMOL visualization notes
│   └── pyrosetta_notebooks_ncaa_coverage.md
├── environments/                       # Conda specs (rosetta + ncaa-qm for macOS & Linux)
├── binder/                             # Repo2Docker / MyBinder configuration
├── notebooks/                          # Numbered 01–05 step notebooks + PyRosettaNotebooks ncAA workflow
├── params/ncaa/3YM/                    # Published QM/RESP benchmark residue (Wijesiri & Brown 2025)
├── scripts/
│   ├── setup.sh                        # Reproducible local Rosetta/PyRosetta conda installer
│   └── ncaa/                           # Pipeline, preflight, SMILES parser, non-α linker builder,
│                                       # Psi4 opt/ESP, PyRESP sync, docking, FlexPepDock, OpenMM MD
└── tests/                              # Unit tests (no proprietary SMILES; verifies tetrazole macrocycle)
```

```bash
conda activate rosetta
python -m unittest discover -s tests -v
```

</details>

---

## Agents Used in Code Development

<details>
<summary><strong>🤖 Transparency Note: AI-Assisted Development (Antigravity + Gemini Neon) &amp; Lessons Learned</strong></summary>

- This repository was developed with coding, debugging, testing, and documentation assistance from **Google Antigravity** powered by **Gemini Neon** (alongside earlier cross-auditing of the parameterization pipeline).
- **Important Real-World Lesson on Scientific Guardrails:**
  - Parameterizing a **non-α heterocyclic backbone linker** inside a cyclic peptide macrocycle proved genuinely challenging because standard α–α amide SMARTS cleavage and Rosetta's `molfile_to_params_polymer.py` assume canonical α-amino acid backbones.
  - During debugging, **Gemini Neon initially suggested omitting/dropping the unrecognized linker block (`BLK1`) so Step 2 would run without error — which the author immediately rejected**.
  - That human-in-the-loop rejection directly established the project's non-negotiable scientific guardrail in [`AGENTS.md`](AGENTS.md): *"A drug macrocycle's structure must never be modified or truncated; if any part cannot be parameterized/built yet, the pipeline must block and explain why, never simulate a different molecule."*
  - Enforcing that constraint led to building the general **non-α backbone linker builder** ([`scripts/ncaa/non_alpha_linker_builder.py`](scripts/ncaa/non_alpha_linker_builder.py)) with explicit `MAINCHAIN_ATOMS`, `CUT_BOND`, `LOWER_CONNECT`/`UPPER_CONNECT`, and AMBER `prepgen` `.mc` generation — preserving **100% of macrocycle heavy atoms** with zero silent modification.

</details>

---

## References & Software Attributions

This workbench integrates and adapts methods from the following open-source packages, repositories, and peer-reviewed publications. Please cite the original authors when using these components in published work:

### Core Parameterization & Whole-Peptide Decomposition
- **Hybrid ncAA QM + RESP Parameterization (PyRosetta + AMBER):** Wijesiri, N. & Brown, B. P. (2025). *Parameterizing Non-Canonical Amino Acids for Cyclic Peptide Simulations*. Upstream scripts: [`brown-laboratory/ncaa_workflow`](https://github.com/brown-laboratory/ncaa_workflow). *(Used for the Ace-ncAA-NMe capping strategy, multi-conformer QM/PyRESP workflow, and dual Rosetta/AMBER parameterization philosophy.)*
- **Whole-Peptide SMILES Auto-Decomposition & Crosslink Detection:** Adapted from **Pep2MARS** ([`jhliTCB/pep2MARS_auto_md_param`](https://github.com/jhliTCB/pep2MARS_auto_md_param)) for cleaving linear/cyclic peptide SMILES into canonical L/D amino acids, deduplicated novel ncAAs, non-α backbone linkers, and covalent crosslink blocks (`BLK*`) in [`scripts/ncaa/peptide_smiles_parser.py`](scripts/ncaa/peptide_smiles_parser.py).
- **1,5-Disubstituted Tetrazole cis-Amide Mimic Linker:** Zabrocki, J., Smith, G. D., Dunbar, J. B., Iijima, H., & Marshall, G. R. (1988). Conformational mimicry. 1. 1,5-Disubstituted tetrazole ring as a surrogate for the cis amide bond. *J. Am. Chem. Soc.*, **110**(17), 5875–5880.

### Quantum Chemistry, Force Fields & Molecular Simulation Engines
- **Psi4 (QM Geometry Optimization & ESP):** Smith, D. G. A. et al. (2020). PSI4 1.4: Open-source software for high-throughput quantum chemistry. *J. Chem. Phys.*, **152**, 184108.
- **PyRosetta & Rosetta (`ref2015`, `SimpleCycpepPredict`, `DockingProtocol`, `FlexPepDock`):**
  - Chaudhury, S., Lyskov, S., & Gray, J. J. (2010). PyRosetta: a script-based interface for implementing molecular modeling algorithms using Rosetta. *Bioinformatics*, **26**(5), 689–691.
  - Alford, R. F. et al. (2017). The Rosetta all-atom energy function for macromolecular modeling and design. *J. Chem. Theory Comput.*, **13**(6), 3031–3048.
  - Gray, J. J. et al. (2003). Protein–protein docking with simultaneous optimization of rigid-body displacement and side-chain conformations (`RosettaDock`). *J. Mol. Biol.*, **331**(1), 281–299.
  - Raveh, B., London, N., & Schueler-Furman, O. (2010). Sub-angstrom modeling of complexes between flexible peptides and globular proteins (`FlexPepDock`). *Proteins*, **78**(9), 2029–2040.
  - Bhardwaj, G. et al. (2016). Accurate de novo design of hyperstable constrained peptides. *Nature*, **538**, 329–335.
  - Official PyRosetta educational protocols: [`RosettaCommons/PyRosetta.notebooks`](https://github.com/RosettaCommons/PyRosetta.notebooks).
- **AmberTools (`tleap`, `antechamber`, `parmchk2`, `PyRESP`, `ff14SB`, `GAFF2`, `TIP3P`):**
  - Case, D. A. et al. (2023). AmberTools. *J. Chem. Inf. Model.*, **63**(20), 6183–6191 (<https://ambermd.org/AmberTools.php>).
  - Maier, J. A. et al. (2015). ff14SB: Improving the accuracy of protein side chain and backbone parameters from ff99SB. *J. Chem. Theory Comput.*, **11**(8), 3696–3713.
  - Wang, J. et al. (2004). Development and testing of a general amber force field (`GAFF`). *J. Comput. Chem.*, **25**(9), 1157–1174.
  - Zhao, S. et al. (2022). PyRESP: A program for electrostatic parameterizations of additive and induced dipole polarizable force fields. *J. Chem. Inf. Model.*, **62**(21), 5066–5076.
  - Jorgensen, W. L. et al. (1983). Comparison of simple potential functions for simulating liquid water (`TIP3P`). *J. Chem. Phys.*, **79**, 926–935.
- **OpenMM (Explicit-Solvent PME / NPT Molecular Dynamics):** Eastman, P. et al. (2024). OpenMM 8: Molecular dynamics simulation with machine learning potentials. *J. Phys. Chem. B*, **128**(1), 109–116 (<https://openmm.org>).
- **Explicit-Solvent AmberTools + OpenMM MD Protocol:** Adapted from [`quantaosun/Ambertools-OpenMM-MD`](https://github.com/quantaosun/Ambertools-OpenMM-MD) for Step 5 (`tleap` `ff14SB` + `gaff2` + `TIP3P` + Na⁺/Cl⁻ neutralization → OpenMM PME + Langevin NPT production in [`scripts/ncaa/run_complex_md.py`](scripts/ncaa/run_complex_md.py) and [`05_step5_explicit_tip3p_openmm_md.ipynb`](notebooks/05_step5_explicit_tip3p_openmm_md.ipynb)), reusing Step 1's one-time QM+RESP ncAA templates instead of re-running small-molecule `antechamber`.

### Cheminformatics, Cloud Hosting & Interactive Workbench
- **RDKit:** Landrum, G. et al. *RDKit: Open-Source Cheminformatics Software* (`ETKDGv3`, `MMFF94s`/`UFF`, SMARTS/SMILES processing, 2D rendering). <https://www.rdkit.org>
- **Open Babel & ParmEd:** O'Boyle, N. M. et al. (2011), *J. Cheminform.* **3**, 33 (Open Babel); [`ParmEd/ParmEd`](https://github.com/ParmEd/ParmEd) (AMBER/OpenMM topology utilities).
- **EPAM Ketcher & `streamlit-ketcher`:** Open-source 2D chemical structure editor integrated into Step 1.
- **`3Dmol.js` & `py3Dmol`:** Rego, N. & Koes, D. (2015). 3Dmol.js: molecular visualization with WebGL. *Bioinformatics*, **31**(8), 1322–1324.
- **Streamlit & Streamlit Community Cloud:** Interactive Python web framework and free cloud frontend hosting (<https://streamlit.io>, <https://streamlit.io/cloud>).
- **Pinggy:** SSH-over-443 HTTPS tunneling used in Split Compute Mode (`cloud_local_split/02_start_tunnel_pinggy.sh`) to securely bridge Streamlit Community Cloud with a local compute workstation (<https://pinggy.io>).
- **JupyterLab, MyBinder & Scientific Python Stack:** Project Jupyter / Binder (`repo2docker`), NumPy, SciPy, Pandas, and Matplotlib powering the numbered notebooks (`notebooks/01_*`–`05_*`), geometry analytics, and trajectory plots.

### Downstream Design & Pose-Confidence Validation
- **ColabDesign / AfDesign:** Ovchinnikov Lab — [`sokrypton/ColabDesign`](https://github.com/sokrypton/ColabDesign); Rettie, S. A. et al. (2023/2025), *Cyclic peptide structure prediction and design using AlphaFold*.
- **Binding Pose Metadynamics (BPMD) & Cloud MD Workflows:**
  - Clark, A. J. et al. (2016). Prediction of protein–ligand binding pose via biased molecular dynamics (`BPMD`). *J. Chem. Theory Comput.*, **12**(6), 2990–2998.
  - Lukauskis, D. et al. (2022). Open binding pose metadynamics: An effective approach for the ranking of protein–ligand binding poses. *J. Chem. Inf. Model.*, **62**(23), 6209–6216 ([`Gervasiolab/OpenBPMD`](https://github.com/Gervasiolab/OpenBPMD)).
  - Arantes, P. R., Polêto, M. D., Pedebos, C., & Ligabue-Braun, R. (2021). Making it Rain: Cloud-based molecular simulations for everyone. *J. Chem. Inf. Model.*, **61**(10), 4852–4856 ([`pablo-arantes/making-it-rain`](https://github.com/pablo-arantes/making-it-rain), [`pablo-arantes/Cloud-Bind`](https://github.com/pablo-arantes/Cloud-Bind)); companion peptide/ligand BPMD workflow [`quantaosun/Dock-MD-BPMD`](https://github.com/quantaosun/Dock-MD-BPMD).
