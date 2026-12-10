#!/usr/bin/env python3
"""
OpenMM Molecular Dynamics Simulation Runner (`simulation.py`).

Role in Pipeline (Section 3.2.3 --> continuation of previous workflow):
    Explicit-solvent all-atom molecular dynamics simulations for L- and
    D-enantiomer peptide systems prepared by AmberTools `tleap`. Supports both single-peptide
    execution (`--index`, designed for parallel Slurm GPU job arrays on Narval) and
    sequential batch loops (`--start` to `--end`).

Simulation Protocol:
    1. Loads periodic box vectors from `system.inpcrd` and initial atomic coordinates
       from `tleap_system.pdb` (avoiding periodic wrapping artifacts).
    2. Configures a Nose-Hoover NPT ensemble (300.0 K, 1.0 bar via MonteCarloBarostat)
       with Particle Mesh Ewald (PME) long-range electrostatics, rigid OPC water,
       and hydrogen mass repartitioning (1.5 amu) at a 2 fs integration timestep.
    3. Runs local energy minimization, 250,000 steps (0.5 ns) of equilibration, and
       20,000,000 steps (40.0 ns) of production dynamics, streaming compact binary
       trajectories to `.xtc` every 100,000 steps (200 frames).
"""

import argparse
from pathlib import Path
import traceback
from openmm import *
from openmm.app import *
from openmm.unit import *


class PeptideSimulationRunner:
    """
    Includes OpenMM force-field, integrator, barostat, and reporter parameters
    to run reproducible NPT molecular dynamics simulations across peptide libraries.
    """

    def __init__(
        self,
        temperature: float = 300.0,
        pressure: float = 1.0,
        dt: float = 0.002,
        equilibration_steps: int = 250_000,
        production_steps: int = 20_000_000,
        SAVE_EVERY: int = 100_000,
    ):
        """
        Initializes physical simulation parameters and reporting intervals.

        Args:
            temperature (float): Target simulation temperature in Kelvin (default: 300.0 K).
            pressure (float): Target isotropic barostat pressure in bar (default: 1.0 bar).
            dt (float): Integration timestep in picoseconds (default: 0.002 ps = 2 fs).
            equilibration_steps (int): Number of velocity-initialized equilibration steps (0.5 ns).
            production_steps (int): Number of NPT production steps (20M steps = 40.0 ns).
            SAVE_EVERY (int): Frame reporting stride in steps (100k steps -> 200 XTC frames).
        """
        # Long-range electrostatics & holonomic bond constraints
        self.nonbonded_method = PME
        self.nonbonded_cutoff = 1.0 * nanometers
        self.constraints = HBonds
        self.rigid_water = True
        self.constraint_tolerance = 1e-6
        self.hydrogen_mass = 1.5 * amu
        self.ewald_error_tolerance = 0.0005
        self.collision_freq = 0.1 / picosecond

        # Thermodynamic integration options
        self.dt = dt * picoseconds
        self.temperature = temperature * kelvin
        self.pressure = pressure * bar
        self.barostat_interval = 500

        # Simulation schedule & checkpoint frequency
        self.equilibration_steps = equilibration_steps
        self.production_steps = production_steps
        self.save_every = SAVE_EVERY
        self.checkpoint_every = self.save_every * 10

    def run(
        self,
        inpcrd_path: Path,
        prmtop_path: Path,
        pdb_path: Path,
        output_dir: Path,
        prefix: str = "sim",
    ) -> None:
        """
        Executes energy minimization, NPT equilibration, and production MD for one peptide.

        Skips immediately if `<output_dir>/<prefix>.xtc` already exists.

        Args:
            inpcrd_path (Path): Path to Amber `system.inpcrd` (provides periodic box vectors).
            prmtop_path (Path): Path to Amber `system.prmtop` topology.
            pdb_path (Path): Path to `tleap_system.pdb` (provides unwrapped initial positions).
            output_dir (Path): Directory where `.xtc`, `.csv`, and `.chk` outputs are written.
            prefix (str): Filename prefix for output trajectory and state logs.

        Returns:
            None
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        out_base = str(output_dir / prefix)

        if Path(f"{out_base}.xtc").exists():
            print(f"[SKIPPED] Trajectory already exists at {out_base}.xtc")
            return

        print(f"Loading files for {output_dir.name}...")
        inpcrd = AmberInpcrdFile(str(inpcrd_path))
        prmtop = AmberPrmtopFile(str(prmtop_path), periodicBoxVectors=inpcrd.boxVectors)
        coordinates = PDBFile(str(pdb_path))

        # Construct periodic OpenMM System with MonteCarloBarostat & Nose-Hoover thermostat
        system = prmtop.createSystem(
            nonbondedMethod=self.nonbonded_method,
            nonbondedCutoff=self.nonbonded_cutoff,
            constraints=self.constraints,
            rigidWater=self.rigid_water,
            ewaldErrorTolerance=self.ewald_error_tolerance,
            hydrogenMass=self.hydrogen_mass,
        )
        system.addForce(MonteCarloBarostat(self.pressure, self.temperature, self.barostat_interval))

        integrator = NoseHooverIntegrator(self.temperature, self.collision_freq, self.dt)
        integrator.setConstraintTolerance(self.constraint_tolerance)

        simulation = Simulation(prmtop.topology, system, integrator)
        simulation.context.setPositions(coordinates.positions)

        print(f"OpenMM platform in use: {simulation.context.getPlatform().getName()}")

        # 1. Local Energy Minimization
        print(f"Running energy minimization for {output_dir.name}...")
        simulation.minimizeEnergy()

        # 2. Thermal & Barometric Equilibration
        print(f"Equilibrating at {self.temperature} for {self.equilibration_steps} steps...")
        simulation.context.setVelocitiesToTemperature(self.temperature)
        simulation.step(self.equilibration_steps)

        # 3. Attach compact XTC, thermodynamic StateData, and Checkpoint reporters
        simulation.reporters.append(XTCReporter(f"{out_base}.xtc", self.save_every))
        simulation.reporters.append(
            StateDataReporter(
                f"{out_base}.csv",
                self.save_every,
                totalSteps=self.production_steps,
                step=True,
                speed=True,
                progress=True,
                potentialEnergy=True,
                kineticEnergy=True,
                temperature=True,
                volume=True,
            )
        )
        simulation.reporters.append(CheckpointReporter(f"{out_base}.chk", self.checkpoint_every))

        print(f"[PRODUCTION] Running {self.production_steps} steps for {output_dir.name}...")
        simulation.currentStep = 0
        simulation.step(self.production_steps)
        print(f"[DONE] Completed {output_dir.name}\n")


def process_peptide(
    peptide_id: str,
    input_root: Path,
    output_root: Path,
    runner: PeptideSimulationRunner,
) -> None:
    """
    Validates required Amber input files for a single peptide folder and runs simulation.

    Args:
        peptide_id (str): Folder name (e.g., `'peptide_12_replicate_50'`).
        input_root (Path): Root directory containing `tleap` input subdirectories.
        output_root (Path): Root directory where simulation results are saved.
        runner (PeptideSimulationRunner): Configured simulation runner instance.

    Returns:
        None
    """
    pep_dir = input_root / peptide_id
    inpcrd_file = pep_dir / "system.inpcrd"
    prmtop_file = pep_dir / "system.prmtop"
    pdb_file = pep_dir / "tleap_system.pdb"
    out_dir = output_root / peptide_id

    if not (inpcrd_file.exists() and prmtop_file.exists() and pdb_file.exists()):
        print(f"[ERROR & SKIPPING] Missing input files in {pep_dir}. Skipping.")
        return

    try:
        runner.run(inpcrd_file, prmtop_file, pdb_file, out_dir, prefix=f"sim_{peptide_id}")
    except Exception as exc:
        print(f"[FAILED] Simulation crashed for {peptide_id}: {exc}")
        traceback.print_exc()


def main() -> None:
    """
    Entry point supporting single-index Slurm array tasks (`--index`) or local
    sequential batch loops (`--start` to `--end`).

    Returns:
        None
    """
    default_input = Path("/home/nate33/scratch/simon_md/inputs")
    default_output = Path("/home/nate33/scratch/simon_md/results")

    parser = argparse.ArgumentParser(description="High-throughput OpenMM Peptide Simulation Pipeline")
    parser.add_argument("--input_dir", type=str, default=str(default_input), help="Root folder containing peptide folders")
    parser.add_argument("--output_dir", type=str, default=str(default_output), help="Root folder for simulation outputs")
    parser.add_argument("--index", type=int, default=None, help="Run a single peptide index (for Slurm Job Arrays)")
    parser.add_argument("--start", type=int, default=1, help="Start index for sequential local batch loop")
    parser.add_argument("--end", type=int, default=5, help="End index for sequential local batch loop")
    parser.add_argument("--steps", type=int, default=20_000_000, help="Production steps")
    parser.add_argument("--replicate_id", type=int, default=50, help="Replicate ID suffix")
    parser.add_argument("--peptide_prefix", type=str, default="peptide", help="Folder prefix (e.g., 'peptide')")
    args = parser.parse_args()

    input_root = Path(args.input_dir)
    output_root = Path(args.output_dir)
    runner = PeptideSimulationRunner(production_steps=args.steps)

    if args.index is not None:
        peptide_id = f"{args.peptide_prefix}_{args.index}_replicate_{args.replicate_id}"
        process_peptide(peptide_id, input_root, output_root, runner)
    else:
        print(f"Running sequential batch from index {args.start} to {args.end}, replicate_{args.replicate_id}")
        for pid in range(args.start, args.end + 1):
            peptide_id = f"{args.peptide_prefix}_{pid}_replicate_{args.replicate_id}"
            process_peptide(peptide_id, input_root, output_root, runner)


if __name__ == "__main__":
    main()
