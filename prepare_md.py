#!/usr/bin/env python3
"""Dock CBGA to the FAD-adjacent active site of THCA synthase and prepare MD."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import requests


PDB_ID = "3VTE"
ACTIVE_SITE_RING_MAX_DISTANCE_ANGSTROM = 6.5
ACTIVE_SITE_RESTRAINT_FORCE_CONSTANT = 3.0
DOCKING_BOX_ANGSTROM = 26.0
# PubChem CID 6449999 is the (2E) CBGA stereoisomer. At pH 7.4 the
# carboxylate is overwhelmingly deprotonated.
CBGA_SMILES = r"CCCCCC1=CC(=C(C(=C1C(=O)[O-])O)C/C=C(\C)/CCC=C(C)C)O"
FAD_RING_ATOMS = {
    "C2", "N3", "C4", "O4", "C4X", "N5", "C5X", "C6", "C7",
    "C8", "C9", "C9A", "N1", "N10", "C10",
}


def executable(name: str) -> str:
    local = Path(sys.executable).parent / name
    if local.is_file():
        return str(local)
    found = shutil.which(name)
    if found:
        return found
    raise RuntimeError(
        f"Required PandaDock command '{name}' not found. Run this script "
        "inside the environment where PandaDock is installed."
    )


def run(command: list[str]) -> None:
    print("[workflow]", " ".join(command), flush=True)
    subprocess.run(command, check=True)


def download(url: str, target: Path) -> None:
    if target.exists():
        return
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    target.write_bytes(response.content)


def extract_chain_a_with_fad(source: Path, destination: Path) -> np.ndarray:
    """Keep the THCA synthase protein and native FAD; discard waters/glycans."""
    protein_lines = []
    fad_lines = []
    fad_serials: set[int] = set()
    ring_coordinates: dict[str, list[float]] = {}
    source_lines = source.read_text().splitlines()
    for line in source_lines:
        if line.startswith("ATOM  ") and line[21:22] == "A":
            protein_lines.append(line.rstrip())
        elif (
            line.startswith("HETATM")
            and line[17:20].strip() == "FAD"
            and line[21:22] == "A"
        ):
            fad_lines.append(line.rstrip())
            fad_serials.add(int(line[6:11]))
            atom_name = line[12:16].strip()
            if atom_name in FAD_RING_ATOMS:
                ring_coordinates[atom_name] = [
                    float(line[30:38]),
                    float(line[38:46]),
                    float(line[46:54]),
                ]

    missing_ring_atoms = FAD_RING_ATOMS - ring_coordinates.keys()
    if missing_ring_atoms:
        raise RuntimeError(
            "3VTE is missing FAD isoalloxazine atoms: "
            + ", ".join(sorted(missing_ring_atoms))
        )
    if not protein_lines or len(fad_lines) < 40:
        raise RuntimeError("3VTE chain A protein or native FAD is incomplete")

    # Keep only intramolecular FAD CONECT records. PDBFixer/PandaDock need
    # these to preserve FAD's graph; the two protein–FAD LINKs are represented
    # explicitly as distance restraints in the short MD preparation.
    fad_bonds = []
    for line in source_lines:
        if not line.startswith("CONECT"):
            continue
        serials = [
            int(line[index:index + 5])
            for index in range(6, len(line), 5)
            if line[index:index + 5].strip()
        ]
        if len(serials) >= 2 and serials[0] in fad_serials and all(
            serial in fad_serials for serial in serials[1:]
        ):
            fad_bonds.append(line.rstrip())

    destination.write_text(
        "\n".join(protein_lines + fad_lines + fad_bonds + ["TER", "END"]) + "\n"
    )
    return np.mean(np.asarray(list(ring_coordinates.values())), axis=0)


def prepare_inputs(workdir: Path) -> tuple[Path, Path, Path, np.ndarray]:
    from rdkit import Chem
    from rdkit.Chem import AllChem

    inputs = workdir / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    pdb_path = inputs / f"{PDB_ID}.pdb"
    fad_sdf = inputs / "FAD_ideal.sdf"
    receptor_raw = inputs / "THCAS_FAD_receptor.pdb"
    ligand_raw = inputs / "CBGA.sdf"

    download(f"https://files.rcsb.org/download/{PDB_ID}.pdb", pdb_path)
    download("https://files.rcsb.org/ligands/download/FAD_ideal.sdf", fad_sdf)
    fad_center = extract_chain_a_with_fad(pdb_path, receptor_raw)

    molecule = Chem.MolFromSmiles(CBGA_SMILES)
    if molecule is None:
        raise RuntimeError("RDKit could not parse the canonical CBGA SMILES")
    molecule = Chem.AddHs(molecule)
    if AllChem.EmbedMolecule(molecule, randomSeed=42) != 0:
        raise RuntimeError("RDKit could not generate a CBGA 3D conformer")
    AllChem.MMFFOptimizeMolecule(molecule, mmffVariant="MMFF94s")
    molecule.SetProp("_Name", "CBGA")
    writer = Chem.SDWriter(str(ligand_raw))
    writer.write(molecule)
    writer.close()

    if Chem.GetFormalCharge(molecule) != -1:
        raise RuntimeError("CBGA input is not the expected pH 7.4 carboxylate")
    return receptor_raw, ligand_raw, fad_sdf, fad_center


def restore_fad_connectivity(source: Path, prepared: Path) -> None:
    """Restore FAD heavy-atom bonds omitted by PandaDock's PDB writer."""
    source_atom_names = {}
    source_fad_serials = set()
    for line in source.read_text().splitlines():
        if line.startswith("HETATM") and line[17:20].strip() == "FAD":
            serial = int(line[6:11])
            source_atom_names[serial] = line[12:16].strip()
            source_fad_serials.add(serial)

    edges = set()
    for line in source.read_text().splitlines():
        if not line.startswith("CONECT"):
            continue
        serials = [
            int(line[index:index + 5])
            for index in range(6, len(line), 5)
            if line[index:index + 5].strip()
        ]
        if len(serials) < 2 or serials[0] not in source_fad_serials:
            continue
        for neighbor in serials[1:]:
            if neighbor in source_fad_serials:
                edges.add(tuple(sorted((serials[0], neighbor))))

    prepared_lines = prepared.read_text().splitlines()
    prepared_serials = {
        line[12:16].strip(): int(line[6:11])
        for line in prepared_lines
        if line.startswith("HETATM") and line[17:20].strip() == "FAD"
    }
    missing_names = set(source_atom_names.values()) - prepared_serials.keys()
    if missing_names:
        raise RuntimeError(
            "PandaDock changed FAD atom names; cannot restore its connectivity: "
            + ", ".join(sorted(missing_names))
        )

    connectivity = []
    for source_a, source_b in sorted(edges):
        atom_a = source_atom_names[source_a]
        atom_b = source_atom_names[source_b]
        serial_a, serial_b = prepared_serials[atom_a], prepared_serials[atom_b]
        connectivity.extend(
            (f"CONECT{serial_a:5d}{serial_b:5d}", f"CONECT{serial_b:5d}{serial_a:5d}")
        )
    if not connectivity:
        raise RuntimeError("The source structure contains no internal FAD connectivity")

    insertion_index = next(
        (i for i, line in enumerate(prepared_lines) if line.startswith("END")),
        len(prepared_lines),
    )
    prepared_lines[insertion_index:insertion_index] = connectivity
    prepared.write_text("\n".join(prepared_lines) + "\n")


def select_site(receptor: Path, fad_center: np.ndarray) -> tuple[np.ndarray, dict]:
    from pandadock.gridbox.cavity_detection import CavityDetectionGridBoxGenerator

    cavities = CavityDetectionGridBoxGenerator().generate(
        str(receptor),
        max_cavities=5,
        min_volume=50.0,
        spacing=0.375,
    )
    if not cavities:
        raise RuntimeError("PandaDock did not find a candidate binding cavity")

    cavity = cavities[0]
    center = np.asarray(cavity.center, dtype=float)
    cofactor_distance = float(np.linalg.norm(center - fad_center))
    if cofactor_distance > 8.0:
        raise RuntimeError(
            "Highest-ranked cavity is not near the FAD active-site landmark "
            f"({cofactor_distance:.2f} A away); refusing to dock to it."
        )
    info = {
        "method": cavity.method_used,
        "confidence": float(cavity.confidence_score),
        "cavity_center_angstrom": center.tolist(),
        "fad_isoalloxazine_center_angstrom": fad_center.tolist(),
        "distance_to_fad_center_angstrom": cofactor_distance,
        "grid_dimensions_angstrom": [26.0, 26.0, 26.0],
        "rationale": "PandaDock cavity center constrained to the FAD-adjacent active site",
    }
    return center, info


def select_pose(
    docking_dir: Path,
    prepared_ligand: Path,
    receptor: Path,
    fad_center: np.ndarray,
) -> tuple[Path, dict]:
    from rdkit import Chem

    pose_file = docking_dir / "poses.sdf"
    validation_file = docking_dir / "pose_validation.json"
    run(
        [
            executable("pandadock"),
            "validate-poses",
            "-p",
            str(pose_file),
            "-r",
            str(receptor),
            "--reference",
            str(prepared_ligand),
            "-o",
            str(validation_file),
        ]
    )
    reports = json.loads(validation_file.read_text())
    poses = [
        molecule
        for molecule in Chem.SDMolSupplier(str(pose_file), removeHs=False)
        if molecule is not None
    ]
    candidates = []
    for item in reports:
        index = item["pose_index"]
        if not item.get("all_passed") or index >= len(poses):
            continue
        pose = poses[index]
        aromatic_indices = [
            atom.GetIdx()
            for atom in pose.GetAtoms()
            if atom.GetIsAromatic() and atom.GetSymbol() != "H"
        ]
        if not aromatic_indices:
            continue
        aromatic_center = np.asarray(
            pose.GetConformer().GetPositions(), dtype=float
        )[aromatic_indices].mean(axis=0)
        distance = float(np.linalg.norm(aromatic_center - fad_center))
        if distance <= ACTIVE_SITE_RING_MAX_DISTANCE_ANGSTROM + 1e-6:
            candidates.append((float(pose.GetProp("score_kcal_per_mol")), index, distance))
    if not candidates:
        raise RuntimeError(
            "No docked pose passed PoseBusters and the FAD-near aromatic-ring "
            f"restraint (centroid <= {ACTIVE_SITE_RING_MAX_DISTANCE_ANGSTROM:.1f} A); "
            "refusing to send a pose to MD."
        )

    _, selected_index, ring_center_distance = min(candidates)
    selected = poses[selected_index]
    selected_path = docking_dir / "CBGA_docked.sdf"
    writer = Chem.SDWriter(str(selected_path))
    writer.write(selected)
    writer.close()

    metrics = reports[selected_index]
    scores = json.loads((docking_dir / "CBGA_summary.json").read_text())
    return selected_path, {
        "selected_pose_index": selected_index,
        "pose_name": selected.GetProp("_Name") if selected.HasProp("_Name") else "",
        "pandaDock_vina_score_kcal_mol": float(
            selected.GetProp("score_kcal_per_mol")
        ),
        "docking_ensemble_score_kcal_mol": scores["ensemble_binding_energy"],
        "docking_ensemble_confidence": scores["ensemble_confidence"],
        "aromatic_ring_centroid_to_fad_isoalloxazine_angstrom": ring_center_distance,
        "active_site_restraint_max_distance_angstrom": ACTIVE_SITE_RING_MAX_DISTANCE_ANGSTROM,
        "pose_validation": metrics,
        "number_of_validated_poses": len(reports),
        "number_of_passing_poses": sum(bool(item.get("all_passed")) for item in reports),
        "number_satisfying_active_site_restraint": len(candidates),
        "selection_rule": (
            "lowest PandaDock score among PoseBusters-passing poses whose CBGA "
            "aromatic-ring centroid satisfies the FAD-near distance restraint"
        ),
    }


def write_active_site_restraint(
    destination: Path, fad_center: np.ndarray
) -> None:
    destination.write_text(
        json.dumps(
            {
                "restraints": [
                    {
                        "target_xyz": fad_center.tolist(),
                        "selector": "smarts:c1ccccc1",
                        "mode": "centroid",
                        "max_dist": ACTIVE_SITE_RING_MAX_DISTANCE_ANGSTROM,
                        "force_constant": ACTIVE_SITE_RESTRAINT_FORCE_CONSTANT,
                        "label": "CBGA aromatic ring centroid near FAD isoalloxazine",
                    }
                ]
            },
            indent=2,
        )
    )


def write_docked_complex(receptor: Path, ligand_sdf: Path, destination: Path) -> None:
    from rdkit import Chem

    molecule = next(
        m for m in Chem.SDMolSupplier(str(ligand_sdf), removeHs=False)
        if m is not None
    )
    receptor_lines = [
        line.rstrip()
        for line in receptor.read_text().splitlines()
        if line.startswith(("ATOM  ", "HETATM", "TER"))
        and not line.startswith("END")
    ]
    ligand_lines = []
    block = Chem.MolToPDBBlock(molecule)
    for serial, line in enumerate(
        (ln for ln in block.splitlines() if ln.startswith(("ATOM  ", "HETATM"))),
        start=90000,
    ):
        line = f"HETATM{serial:5d}" + line[11:]
        line = line[:17] + "CBG" + " Z" + f"{1:4d}" + line[26:]
        ligand_lines.append(line)
    destination.write_text(
        "\n".join(receptor_lines + ["TER"] + ligand_lines + ["END"]) + "\n"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Dock CBGA with PandaDock to FAD-bearing THCA synthase and prepare a short MD movie."
    )
    parser.add_argument("--output-dir", type=Path, default=Path("thca_workflow"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--exhaustiveness", type=int, default=16)
    parser.add_argument("--num-poses", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--md-steps", type=int, default=5000)
    parser.add_argument("--skip-md", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        workdir = args.output_dir.resolve()
        workdir.mkdir(parents=True, exist_ok=True)
        receptor_raw, ligand_raw, fad_sdf, fad_center = prepare_inputs(workdir)

        prepared_dir = workdir / "pandadock_prepared"
        run(
            [
                executable("pandadock-prepare"),
                "-r",
                str(receptor_raw),
                "-l",
                str(ligand_raw),
                "--ph",
                "7.4",
                "--minimize-ligand",
                "-o",
                str(prepared_dir),
            ]
        )
        receptor = prepared_dir / "intermediate" / "receptor_processed.pdb"
        ligand = prepared_dir / "intermediate" / "ligand_processed.sdf"
        if not receptor.exists() or not ligand.exists():
            raise RuntimeError("PandaDock preparation did not produce both input structures")
        restore_fad_connectivity(receptor_raw, receptor)
        fad_atoms = [
            line for line in receptor.read_text().splitlines()
            if line.startswith("HETATM") and line[17:20].strip() == "FAD"
        ]
        if len(fad_atoms) < 40:
            raise RuntimeError("PandaDock preprocessing did not preserve the FAD cofactor")
        from openmm.app import PDBFile

        prepared_structure = PDBFile(str(receptor))
        fad_atoms_in_topology = {
            atom for atom in prepared_structure.topology.atoms()
            if atom.residue.name == "FAD"
        }
        fad_bond_count = sum(
            atom1 in fad_atoms_in_topology and atom2 in fad_atoms_in_topology
            for atom1, atom2 in prepared_structure.topology.bonds()
        )
        if fad_bond_count < 80:
            raise RuntimeError(
                "PandaDock preprocessing lost FAD's internal covalent graph "
                f"({fad_bond_count} FAD bonds detected); refusing MD setup."
            )

        center, site_info = select_site(receptor, fad_center)
        restraint_file = prepared_dir / "active_site_restraint.json"
        write_active_site_restraint(restraint_file, fad_center)
        docking_dir = workdir / "docking"
        run(
            [
                executable("pandadock"),
                "dock",
                "-r",
                str(receptor),
                "-l",
                str(ligand),
                "--center",
                *(f"{value:.3f}" for value in center),
                "--box",
                str(DOCKING_BOX_ANGSTROM),
                str(DOCKING_BOX_ANGSTROM),
                str(DOCKING_BOX_ANGSTROM),
                "--restraints-file",
                str(restraint_file),
                "--scoring",
                "vina",
                "-n",
                str(args.num_poses),
                "-e",
                str(args.exhaustiveness),
                "-j",
                str(args.workers),
                "--seed",
                str(args.seed),
                "--waters",
                "strip",
                "-o",
                str(docking_dir),
            ]
        )
        selected_sdf, docking_report = select_pose(
            docking_dir, ligand, receptor, fad_center
        )
        complex_path = workdir / "THCAS_FAD_CBGA_docked_complex.pdb"
        write_docked_complex(receptor, selected_sdf, complex_path)

        report = {
            "target": "Cannabis sativa tetrahydrocannabinolic acid synthase",
            "pdb_id": PDB_ID,
            "pdb_resolution_angstrom": 2.75,
            "native_cofactor": "FAD retained as a rigid receptor component during docking",
            "prepared_fad_internal_bonds": fad_bond_count,
            "native_fad_bicovalent_links": ["His114 ND1–FAD C8M", "Cys176 SG–FAD C6"],
            "ligand": {
                "name": "CBGA",
                "pubchem_cid": 6449999,
                "isomeric_state": "(2E)",
                "formal_charge_at_pH_7_4": -1,
            },
            "binding_site": site_info,
            "active_site_pose_constraint": {
                "type": "PandaDock flat-bottom restraint on CBGA aromatic-ring centroid",
                "target": "FAD isoalloxazine-ring centroid",
                "maximum_distance_angstrom": ACTIVE_SITE_RING_MAX_DISTANCE_ANGSTROM,
                "force_constant_kcal_mol_angstrom2": ACTIVE_SITE_RESTRAINT_FORCE_CONSTANT,
                "docking_box_dimensions_angstrom": [DOCKING_BOX_ANGSTROM] * 3,
            },
            "docking": docking_report,
            "interpretation": (
                "Computational docking pose hypothesis, not a measured binding mode or affinity. "
                "The crystal structure has no CBGA co-crystal ligand."
            ),
        }
        (workdir / "workflow_report.json").write_text(json.dumps(report, indent=2))

        if not args.skip_md:
            movie_dir = workdir / "simulation_movie"
            run(
                [
                    sys.executable,
                    str(Path(__file__).with_name("run_and_render_movie.py")),
                    "--receptor",
                    str(receptor),
                    "--ligand",
                    str(selected_sdf),
                    "--fad-sdf",
                    str(fad_sdf),
                    "--output-dir",
                    str(movie_dir),
                    "--steps",
                    str(args.md_steps),
                ]
            )
        print(f"\nDocking workflow complete: {workdir}")
        return 0
    except Exception as exc:
        print(f"[workflow] ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
