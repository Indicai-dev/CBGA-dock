# CBGA docking and short MD visualization

This workflow docks cannabigerolic acid (CBGA) into the FAD-adjacent active
site of *Cannabis sativa* tetrahydrocannabinolic acid synthase (THCA synthase),
then minimizes the selected pose and produces a short implicit-solvent MD
visualization. The receptor structure is PDB 3VTE (2.75 Å); it is not MAO-B.

## Requirements

Use Python 3.11 in an environment with PandaDock, OpenMM, OpenFF, RDKit,
`openmmforcefields`, `requests`, Matplotlib, and `ffmpeg` installed. For example:

```bash
python -m pip install pandadock openmm openmmforcefields openff-toolkit rdkit requests matplotlib
```

`ffmpeg` must also be available on `PATH`. PandaDock's CLI commands
`pandadock-prepare` and `pandadock` must resolve in the same environment.

## Run

```bash
python prepare_md.py --output-dir thca_workflow
```

The script downloads 3VTE and the RCSB FAD ideal structure, preserves chain A
and native FAD (including its internal connectivity), and retains the
crystallographic His114–FAD C8M and Cys176–FAD C6 attachment records for
reporting. PandaDock prepares the receptor and the (2E), carboxylate CBGA
microspecies (formal charge -1), detects a cavity near the FAD isoalloxazine
ring, docks the ligand, and validates poses with PoseBusters using the prepared
ligand as its reference. The best-ranked passing pose is written into a
protein/FAD/CBGA PDB complex. Because PandaDock's prepared PDB does not retain
FAD's heavy-atom CONECT graph, the workflow restores that graph from the
crystallographic structure and verifies the resulting topology before MD.
Docking uses a 26 Å box and a PandaDock flat-bottom distance restraint on the
CBGA aromatic-ring centroid, limiting it to 6.5 Å from the FAD
isoalloxazine-ring centroid. Selection requires both PoseBusters acceptance
and satisfaction of that active-site restraint.

OpenMM then builds a GAFF/Amber system with implicit OBC1 solvent, minimizes
the selected complex, runs a short restrained trajectory, and encodes a movie.
Useful outputs include:

- `THCAS_FAD_CBGA_docked_complex.pdb`
- `workflow_report.json`
- `simulation_movie/minimized_complex.pdb`
- `simulation_movie/trajectory.dcd` and `trajectory.pdb`
- `simulation_movie/simulation_report.json`
- `simulation_movie/simulation.mp4`

The movie's local panel renders bonded CBGA, nearby protein pocket residues,
and FAD from each trajectory frame. To regenerate it from an existing
trajectory without rerunning MD:

```bash
python run_and_render_movie.py \
  --receptor thca_workflow/pandadock_prepared/intermediate/receptor_processed.pdb \
  --ligand thca_workflow/docking/CBGA_docked.sdf \
  --fad-sdf thca_workflow/inputs/FAD_ideal.sdf \
  --output-dir thca_workflow/simulation_movie \
  --render-only
```

## Visualization palette

The project's default visualization palette is near-black background, graphite
protein shell, dark-green active-site contacts, teal CBGA, yellow FAD, and red
oxygen atoms. It is used by the movie renderer and saved as a reusable
ChimeraX command preset at `thca_workflow/CBGA_dark_theme.cxc`. To apply it in
ChimeraX, open the complex and run `open thca_workflow/CBGA_dark_theme.cxc`.
The publication figure is `thca_workflow/CBGA_active_site_publication.png`.

For docking and complex output without the MD/movie stage:

```bash
python prepare_md.py --output-dir thca_workflow --skip-md
```

Use `--md-steps`, `--workers`, `--exhaustiveness`, and `--num-poses` to control
run length and docking compute. Re-running reuses downloaded source files and
overwrites generated workflow outputs in the selected output directory.

## Scientific scope

The CBGA pose is a computational hypothesis; 3VTE does not contain a CBGA
co-crystal. FAD is retained during docking and its native attachment geometry
is represented during the short OpenMM run by FAD positional restraints and
two distance springs. Those restraints are not a full bonded force-field
parameterization of the bicovalent flavin-protein adduct. The short implicit
trajectory is for visualization and local pose relaxation, not production
free-energy, catalytic, or stability inference.
The FAD small-molecule template uses the neutral RCSB ideal component; its
physiological protonation and adduct-specific bonded parameters are therefore
approximate as well.
