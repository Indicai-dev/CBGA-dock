#!/usr/bin/env python3
"""Minimize and run a short restrained, implicit-solvent OpenMM trajectory."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = {
    "background": "#050807",
    "protein": "#414947",
    "protein_global": "#596360",
    "protein_highlight": "#176b4f",
    "ligand": "#20c9b5",
    "fad": "#f2d04e",
    "oxygen": "#ff3030",
    "text": "#d9e3df",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--receptor", type=Path, required=True)
    parser.add_argument("--ligand", type=Path, required=True)
    parser.add_argument("--fad-sdf", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("simulation_movie"))
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--report-interval", type=int, default=100)
    parser.add_argument("--minimize-iterations", type=int, default=1500)
    parser.add_argument("--temperature", type=float, default=300.0)
    parser.add_argument("--timestep-fs", type=float, default=2.0)
    parser.add_argument(
        "--render-only",
        action="store_true",
        help="Render an existing trajectory without running or overwriting MD outputs",
    )
    return parser.parse_args()


def catalytic_link_atoms(topology, positions):
    """Find the crystallographic His114–FAD and Cys176–FAD link endpoints."""
    from openmm import unit

    atom_index = {atom: i for i, atom in enumerate(topology.atoms())}
    fad_atoms = {
        atom.name: atom
        for residue in topology.residues()
        if residue.name == "FAD"
        for atom in residue.atoms()
    }
    if "C6" not in fad_atoms or "C8M" not in fad_atoms:
        raise RuntimeError("Prepared receptor is missing FAD C6 or C8M")

    def nearest(residue_name, atom_name, fad_name):
        target = np.asarray(
            positions[atom_index[fad_atoms[fad_name]]].value_in_unit(
                unit.nanometer
            ),
            dtype=float,
        )
        candidates = [
            atom for atom in topology.atoms()
            if atom.residue.name == residue_name and atom.name == atom_name
        ]
        if not candidates:
            raise RuntimeError(
                f"Could not locate catalytic {residue_name}:{atom_name} for FAD link"
            )
        candidate = min(
            candidates,
            key=lambda atom: np.linalg.norm(
                np.asarray(
                    positions[atom_index[atom]].value_in_unit(
                        unit.nanometer
                    ),
                    dtype=float,
                )
                - target
            ),
        )
        distance = np.linalg.norm(
            np.asarray(
                positions[atom_index[candidate]].value_in_unit(
                    unit.nanometer
                ),
                dtype=float,
            )
            - target
        )
        if not 0.12 <= distance <= 0.25:
            raise RuntimeError(
                f"Expected native {residue_name}:{atom_name}–FAD {fad_name} "
                f"link near 1.5–1.9 A; observed {distance * 10:.2f} A"
            )
        return candidate, fad_atoms[fad_name], float(distance)

    return [
        nearest("CYS", "SG", "C6"),
        nearest("HIS", "ND1", "C8M"),
    ]


def create_simulation(args):
    import openmm
    from openmm import LangevinMiddleIntegrator, XmlSerializer, unit
    from openmm.app import (
        DCDReporter,
        HBonds,
        Modeller,
        NoCutoff,
        PDBFile,
        PDBReporter,
        Simulation,
    )
    from openmmforcefields.generators import SystemGenerator
    from openff.toolkit.topology import Molecule
    from rdkit import Chem

    args.output_dir.mkdir(parents=True, exist_ok=True)
    fad_mol = next(
        (m for m in Chem.SDMolSupplier(str(args.fad_sdf), removeHs=False) if m),
        None,
    )
    ligand_mol = next(
        (m for m in Chem.SDMolSupplier(str(args.ligand), removeHs=False) if m),
        None,
    )
    if fad_mol is None or ligand_mol is None:
        raise RuntimeError("Could not read the selected FAD or docked CBGA structure")
    fad_mol = Chem.AddHs(fad_mol, addCoords=True)
    ligand_mol = Chem.AddHs(ligand_mol, addCoords=True)
    fad_off = Molecule.from_rdkit(fad_mol, allow_undefined_stereo=True)
    ligand_off = Molecule.from_rdkit(ligand_mol, allow_undefined_stereo=True)

    pdb = PDBFile(str(args.receptor))
    modeller = Modeller(pdb.topology, pdb.positions)
    modeller.add(
        ligand_off.to_topology().to_openmm(),
        ligand_off.conformers[0].to_openmm(),
    )
    list(modeller.topology.residues())[-1].name = "CBG"

    system_generator = SystemGenerator(
        forcefields=["amber/ff14SB.xml", "implicit/obc1.xml"],
        small_molecule_forcefield="gaff-2.11",
        molecules=[fad_off, ligand_off],
        cache=str(args.output_dir / "gaff_template_cache.json"),
        forcefield_kwargs={"constraints": HBonds},
        nonperiodic_forcefield_kwargs={"nonbondedMethod": NoCutoff},
    )
    system = system_generator.create_system(
        modeller.topology,
        molecules=[fad_off, ligand_off],
    )

    atom_indices = {atom: index for index, atom in enumerate(modeller.topology.atoms())}
    fad_restraint = openmm.CustomExternalForce(
        "0.5*k*((x-x0)^2+(y-y0)^2+(z-z0)^2)"
    )
    fad_restraint.addGlobalParameter(
        "k", 2500.0
    )
    for parameter in ("x0", "y0", "z0"):
        fad_restraint.addPerParticleParameter(parameter)
    for atom in modeller.topology.atoms():
        if atom.residue.name == "FAD":
            xyz = modeller.positions[atom_indices[atom]].value_in_unit(unit.nanometer)
            fad_restraint.addParticle(atom_indices[atom], list(xyz))
    system.addForce(fad_restraint)

    crosslink_force = openmm.CustomBondForce("0.5*k*(r-r0)^2")
    crosslink_force.addPerBondParameter("k")
    crosslink_force.addPerBondParameter("r0")
    link_info = []
    native_residues = {
        ("CYS", "SG", "C6"): "Cys176",
        ("HIS", "ND1", "C8M"): "His114",
    }
    for protein_atom, fad_atom, distance in catalytic_link_atoms(
        modeller.topology, modeller.positions
    ):
        crosslink_force.addBond(
            atom_indices[protein_atom],
            atom_indices[fad_atom],
            [20000.0, distance],
        )
        native_residue = native_residues[
            (protein_atom.residue.name, protein_atom.name, fad_atom.name)
        ]
        link_info.append(
            f"{native_residue} {protein_atom.name}-FAD {fad_atom.name}"
            f" ({distance * 10:.2f} A; prepared residue {protein_atom.residue.id})"
        )
    system.addForce(crosslink_force)

    if system.getNumParticles() != modeller.topology.getNumAtoms():
        raise RuntimeError("OpenMM system particle count does not match the complex topology")

    integrator = LangevinMiddleIntegrator(
        args.temperature * unit.kelvin,
        1.0 / unit.picosecond,
        args.timestep_fs * unit.femtoseconds,
    )
    simulation = Simulation(modeller.topology, system, integrator)
    simulation.context.setPositions(modeller.positions)
    initial_energy = simulation.context.getState(getEnergy=True).getPotentialEnergy()
    print(f"[md] Initial potential energy: {initial_energy}", flush=True)
    print(f"[md] Restraining native FAD links: {', '.join(link_info)}", flush=True)

    print("[md] Minimizing docked complex", flush=True)
    simulation.minimizeEnergy(maxIterations=args.minimize_iterations)
    minimized_state = simulation.context.getState(getPositions=True, getEnergy=True)
    minimized_energy = minimized_state.getPotentialEnergy()
    with open(args.output_dir / "minimized_complex.pdb", "w") as handle:
        PDBFile.writeFile(modeller.topology, minimized_state.getPositions(), handle)

    simulation.context.setVelocitiesToTemperature(args.temperature * unit.kelvin)
    simulation.reporters.append(
        DCDReporter(
            str(args.output_dir / "trajectory.dcd"),
            args.report_interval,
        )
    )
    simulation.reporters.append(
        PDBReporter(
            str(args.output_dir / "trajectory.pdb"),
            args.report_interval,
        )
    )
    print(
        f"[md] Running {args.steps * args.timestep_fs / 1000.0:.2f} ps "
        "implicit-solvent MD",
        flush=True,
    )
    simulation.step(args.steps)
    final_state = simulation.context.getState(getPositions=True, getEnergy=True)
    with open(args.output_dir / "final_complex.pdb", "w") as handle:
        PDBFile.writeFile(modeller.topology, final_state.getPositions(), handle)

    with open(args.output_dir / "openmm_system.xml", "w") as handle:
        handle.write(XmlSerializer.serialize(system))
    with open(args.output_dir / "integrator.xml", "w") as handle:
        handle.write(XmlSerializer.serialize(integrator))
    report = {
        "engine": "OpenMM",
        "solvation": "implicit OBC1",
        "simulation_steps": args.steps,
        "timestep_fs": args.timestep_fs,
        "duration_ps": args.steps * args.timestep_fs / 1000.0,
        "trajectory_frames": args.steps // args.report_interval,
        "system_particles": system.getNumParticles(),
        "initial_potential_energy": str(initial_energy),
        "minimized_potential_energy": str(minimized_energy),
        "final_potential_energy": str(final_state.getPotentialEnergy()),
        "fad_restraint": "native FAD coordinates restrained; dual covalent links represented by distance springs",
        "fad_force_field_model": (
            "GAFF template from the neutral RCSB ideal FAD component; "
            "cofactor protonation and covalent-adduct bonded terms are approximate"
        ),
        "covalent_link_springs": link_info,
        "limitations": (
            "Short implicit-solvent trajectory for visualization and pose relaxation, not production MD. "
            "FAD link distance springs and positional restraints do not reproduce the full bonded "
            "force-field terms of the bicovalent flavin adduct."
        ),
    }
    (args.output_dir / "simulation_report.json").write_text(json.dumps(report, indent=2))
    return args.receptor


def render_movie(args, receptor_path: Path) -> None:
    from openmm.app import PDBFile
    from rdkit import Chem

    trajectory_path = args.output_dir / "trajectory.pdb"
    pdb_text = trajectory_path.read_text()
    models = [
        section for section in pdb_text.split("MODEL ")
        if "ENDMDL" in section
    ]
    if not models:
        raise RuntimeError("OpenMM produced no trajectory frames")

    receptor = PDBFile(str(receptor_path))
    ligand_mol = next(
        (m for m in Chem.SDMolSupplier(str(args.ligand), removeHs=False) if m),
        None,
    )
    if ligand_mol is None:
        raise RuntimeError("Could not load docked CBGA for bonded rendering")
    ligand_heavy_indices = [
        atom.GetIdx() for atom in ligand_mol.GetAtoms()
        if atom.GetSymbol() != "H"
    ]
    ligand_bonds = [
        (bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())
        for bond in ligand_mol.GetBonds()
        if bond.GetBeginAtom().GetSymbol() != "H"
        and bond.GetEndAtom().GetSymbol() != "H"
    ]

    def atom_key(chain_id, residue_name, residue_id, atom_name):
        return (chain_id, residue_name, residue_id, atom_name)

    receptor_atom_by_key = {
        atom_key(
            atom.residue.chain.id,
            atom.residue.name,
            atom.residue.id,
            atom.name,
        ): atom
        for atom in receptor.topology.atoms()
    }

    frames = args.output_dir / "frames"
    frames.mkdir(exist_ok=True)
    total_steps = len(models) * args.report_interval
    duration_ps = total_steps * args.timestep_fs / 1000.0
    for frame_index, model in enumerate(models, start=1):
        frame_atoms = {}
        protein_ca = []
        ligand_lines = []
        for line in model.splitlines():
            if not line.startswith(("ATOM  ", "HETATM")):
                continue
            try:
                xyz = np.asarray(
                    [float(line[30:38]), float(line[38:46]), float(line[46:54])],
                    dtype=float,
                )
            except ValueError:
                continue
            chain_id = line[21:22].strip()
            residue_name = line[17:20].strip()
            residue_id = line[22:26].strip()
            atom_name = line[12:16].strip()
            element = line[76:78].strip().upper()
            if residue_name == "CBG":
                ligand_lines.append((xyz, element))
                continue
            key = atom_key(chain_id, residue_name, residue_id, atom_name)
            frame_atoms[key] = (xyz, element)
            if residue_name != "FAD" and element != "H" and atom_name == "CA":
                protein_ca.append(xyz)

        if len(ligand_lines) != ligand_mol.GetNumAtoms():
            raise RuntimeError(
                "Trajectory CBGA atom count does not match the docked ligand "
                f"({len(ligand_lines)} != {ligand_mol.GetNumAtoms()})"
            )
        if [element for _, element in ligand_lines] != [
            atom.GetSymbol().upper() for atom in ligand_mol.GetAtoms()
        ]:
            raise RuntimeError("Trajectory CBGA atom order differs from the docked SDF")
        ligand_all = np.asarray([xyz for xyz, _ in ligand_lines], dtype=float)
        ligand = ligand_all[ligand_heavy_indices]
        ca = np.asarray(protein_ca, dtype=float)
        if not len(ca) or not len(ligand):
            raise RuntimeError("Trajectory frame is missing protein CA or docked CBGA atoms")

        residue_positions = {}
        for key, (xyz, element) in frame_atoms.items():
            if key[1] == "FAD" or element == "H":
                continue
            residue_positions.setdefault(key[:3], []).append(xyz)
        residue_distances = {
            residue_key: float(
                np.min(
                    np.linalg.norm(
                        np.asarray(points)[:, None, :] - ligand[None, :, :],
                        axis=2,
                    )
                )
            )
            for residue_key, points in residue_positions.items()
        }
        nearby_residues = {
            residue_key for residue_key, distance in residue_distances.items()
            if distance <= 8.0
        }
        highlighted_residues = {
            residue_key for residue_key, distance in residue_distances.items()
            if distance <= 4.2
        }
        nearby_keys = {
            key for key in frame_atoms
            if key[:3] in nearby_residues and frame_atoms[key][1] != "H"
        }
        highlighted_keys = {
            key for key in nearby_keys if key[:3] in highlighted_residues
        }
        fad_keys = {
            key for key in frame_atoms
            if key[1] == "FAD"
            and frame_atoms[key][1] != "H"
            and np.min(
                np.linalg.norm(frame_atoms[key][0][None, :] - ligand, axis=1)
            ) <= 11.0
        }
        if len(fad_keys) < 10:
            raise RuntimeError("Trajectory FAD is not present beside docked CBGA")
        pocket_keys = nearby_keys | fad_keys

        fig = plt.figure(figsize=(13, 6.5), dpi=110)
        fig.patch.set_facecolor(COLORS["background"])
        global_ax = fig.add_subplot(121, projection="3d")
        local_ax = fig.add_subplot(122, projection="3d")
        for ax in (global_ax, local_ax):
            ax.set_facecolor(COLORS["background"])
            ax.xaxis.pane.set_facecolor(COLORS["background"])
            ax.yaxis.pane.set_facecolor(COLORS["background"])
            ax.zaxis.pane.set_facecolor(COLORS["background"])
        global_ax.scatter(*ca.T, s=2, c=COLORS["protein_global"], alpha=0.60)
        fad_coords = np.asarray(
            [frame_atoms[key][0] for key in frame_atoms if key[1] == "FAD"
             and frame_atoms[key][1] != "H"],
            dtype=float,
        )
        global_ax.scatter(*fad_coords.T, s=8, c=COLORS["fad"], alpha=0.95)
        global_ax.scatter(*ligand.T, s=12, c=COLORS["ligand"], alpha=0.98)
        global_ax.set_title("THCA synthase", color=COLORS["text"])
        global_ax.set_axis_off()
        global_ax.view_init(elev=20, azim=32)
        global_points = np.vstack((ca, fad_coords, ligand))
        global_center = global_points.mean(axis=0)
        radius = max(40.0, float(np.max(np.ptp(global_points, axis=0)) / 2 + 5.0))
        global_ax.set_xlim(global_center[0] - radius, global_center[0] + radius)
        global_ax.set_ylim(global_center[1] - radius, global_center[1] + radius)
        global_ax.set_zlim(global_center[2] - radius, global_center[2] + radius)

        for atom1, atom2 in receptor.topology.bonds():
            key1 = atom_key(
                atom1.residue.chain.id,
                atom1.residue.name,
                atom1.residue.id,
                atom1.name,
            )
            key2 = atom_key(
                atom2.residue.chain.id,
                atom2.residue.name,
                atom2.residue.id,
                atom2.name,
            )
            if key1 not in pocket_keys or key2 not in pocket_keys:
                continue
            if key1 not in frame_atoms or key2 not in frame_atoms:
                continue
            color = (
                COLORS["fad"]
                if key1[1] == "FAD" and key2[1] == "FAD"
                else COLORS["protein_highlight"]
                if key1 in highlighted_keys and key2 in highlighted_keys
                else COLORS["protein"]
            )
            local_ax.plot(
                *np.asarray([frame_atoms[key1][0], frame_atoms[key2][0]]).T,
                color=color,
                linewidth=2.2 if color == COLORS["fad"] else 1.7,
                alpha=0.95,
                zorder=2,
            )

        for first, second in ligand_bonds:
            local_ax.plot(
                *ligand_all[[first, second]].T,
                color=COLORS["ligand"],
                linewidth=3.0,
                solid_capstyle="round",
                zorder=5,
            )
        ligand_colors = {
            "C": COLORS["ligand"],
            "O": COLORS["oxygen"],
            "N": COLORS["protein_highlight"],
            "P": COLORS["fad"],
            "S": COLORS["fad"],
        }
        for atom_index in ligand_heavy_indices:
            element = ligand_mol.GetAtomWithIdx(atom_index).GetSymbol()
            local_ax.scatter(
                *ligand_all[atom_index],
                s=30 if element != "C" else 19,
                c=ligand_colors.get(element, COLORS["ligand"]),
                edgecolors=COLORS["background"],
                linewidths=0.55,
                depthshade=False,
                zorder=6,
            )
        outer_points = np.asarray(
            [frame_atoms[key][0] for key in nearby_keys if key not in highlighted_keys]
        )
        if len(outer_points):
            local_ax.scatter(
                *outer_points.T,
                s=7,
                c=COLORS["protein"],
                alpha=0.60,
                depthshade=False,
                zorder=1,
            )
        highlight_points = np.asarray(
            [frame_atoms[key][0] for key in highlighted_keys]
        )
        if len(highlight_points):
            local_ax.scatter(
                *highlight_points.T,
                s=9,
                c=COLORS["protein_highlight"],
                alpha=0.92,
                depthshade=False,
                zorder=3,
            )
        fad_local_points = np.asarray(
            [frame_atoms[key][0] for key in fad_keys]
        )
        local_ax.scatter(
            *fad_local_points.T,
            s=9,
            c=COLORS["fad"],
            alpha=0.95,
            depthshade=False,
            zorder=4,
        )
        local_ax.legend(
            handles=[
                plt.Line2D([0], [0], color=COLORS["ligand"], marker="o",
                           markersize=5, label="CBGA", linewidth=3),
                plt.Line2D([0], [0], color=COLORS["protein_highlight"],
                           label="Active-site contacts", linewidth=2),
                plt.Line2D([0], [0], color=COLORS["protein"],
                           label="Pocket", linewidth=2),
                plt.Line2D([0], [0], color=COLORS["fad"],
                           label="FAD", linewidth=3),
            ],
            loc="upper left",
            frameon=True,
            facecolor=COLORS["background"],
            edgecolor=COLORS["protein"],
            labelcolor=COLORS["text"],
        )
        local_ax.set_title("FAD-adjacent binding site", color=COLORS["text"])
        local_ax.set_axis_off()
        local_ax.view_init(elev=20, azim=32)
        local_points = np.asarray(
            [frame_atoms[key][0] for key in pocket_keys if key in frame_atoms]
        )
        local_center = local_points.mean(axis=0)
        local_radius = 11.0
        local_ax.set_xlim(local_center[0] - local_radius, local_center[0] + local_radius)
        local_ax.set_ylim(local_center[1] - local_radius, local_center[1] + local_radius)
        local_ax.set_zlim(local_center[2] - local_radius, local_center[2] + local_radius)
        time_ps = (frame_index - 1) * args.report_interval * args.timestep_fs / 1000.0
        fig.suptitle(
            f"CBGA docked to THCA synthase | implicit-solvent MD | {time_ps:.2f} / {duration_ps:.2f} ps",
            fontsize=13,
            color=COLORS["text"],
        )
        fig.text(
            0.5,
            0.02,
            "Local view shows bonded CBGA, FAD, and protein pocket atoms from the trajectory",
            ha="center",
            fontsize=9,
            color=COLORS["text"],
        )
        fig.tight_layout(rect=(0, 0.05, 1, 0.94))
        fig.savefig(frames / f"frame_{frame_index:04d}.png")
        plt.close(fig)

    movie_path = args.output_dir / "simulation.mp4"
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is required to encode the simulation movie")
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-framerate",
            "8",
            "-i",
            str(frames / "frame_%04d.png"),
            "-vf",
            "scale=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p",
            "-c:v",
            "libx264",
            "-crf",
            "20",
            str(movie_path),
        ],
        check=True,
        timeout=300,
    )
    print(f"[movie] Saved {movie_path}", flush=True)


def main() -> int:
    args = parse_args()
    try:
        if args.render_only:
            receptor = args.receptor
            if not (args.output_dir / "trajectory.pdb").is_file():
                raise RuntimeError("--render-only requires an existing trajectory.pdb")
        else:
            receptor = create_simulation(args)
        render_movie(args, receptor)
    except Exception as exc:
        print(f"[md] ERROR: {exc}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
