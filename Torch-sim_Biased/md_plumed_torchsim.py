#!/usr/bin/env python
"""
OPES (PLUMED) + MACE MD with torch_sim, in batch (several replicas/systems at once).

Idea: torch_sim calls model(state) at every step. PlumedBiasedModel wraps the MACE model
and adds the energy and forces of the PLUMED bias to it (one PLUMED instance per system).
The dynamics (nvt_vrescale = Bussi) is the same function you were already using.

Units (torch_sim MetalUnits): eV, Å, ps, amu.

PLUMED inputs
-------------
By default one plumed.dat is written per system/replica (see write_plumed_input).
With --plumed_files you can pass your own inputs instead: the number of files must be
equal to the number of calculations in the batch (len(--systems) * --nrep), in the same
order as the calculations (system-major, replica-minor). Each file is copied to
<run_dir>/plumed.dat after replacing the placeholder __RDIR__ by the absolute path of
the run directory, so that every calculation writes its own files, e.g.:

    opes: OPES_METAD ... STATE_WFILE=__RDIR__/STATES
    PRINT ARG=* STRIDE=20 FILE=__RDIR__/COLVAR
    fit: FIT_TO_TEMPLATE REFERENCE=__RDIR__/ref.pdb TYPE=OPTIMAL   # ref.pdb is written for you

Custom inputs should keep the line "UNITS LENGTH=A ENERGY=eV" (MD units are eV and Å).
"""
import argparse
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch_sim as ts
from ase import Atoms
from ase.constraints import FixCom
from ase.io import read
from ase.io import write as ase_write
from ase.units import kB
from ase.calculators.singlepoint import SinglePointCalculator
from torch_sim.integrators.md import initialize_momenta
from torch_sim.integrators.nvt import nvt_vrescale_init, nvt_vrescale_step
from torch_sim.models.interface import ModelInterface
from torch_sim.units import MetalUnits as Units


# ----------------------------------------------------------------------------
# PLUMED input (same as the ASE script, one per system, with absolute paths)
# ----------------------------------------------------------------------------
def split_indices(atoms):
    """(1-based) indices of the O atoms of the top and bottom faces. Expected order:
    Ti/C, top O, bottom O, water (O, H, H)."""
    Z = atoms.get_atomic_numbers()
    nat = len(atoms)
    O_idx = np.argwhere(Z == 8).flatten()
    assert O_idx[-1] == nat - 3, "The water O should be the third atom counting from the end"
    assert Z[-2] == 1 and Z[-1] == 1, "The last two atoms should be H"
    O_surf = O_idx[:-1]
    assert len(O_surf) % 2 == 0, f"Odd number of O atoms in the flake: {len(O_surf)}"
    n = len(O_surf) // 2
    return O_surf[:n] + 1, O_surf[n:] + 1


def write_plumed_input(atoms, rdir, bias, cvs, barrier, temperature, interval_info):
    rdir = Path(rdir).resolve()
    rdir.mkdir(parents=True, exist_ok=True)
    Z = atoms.get_atomic_numbers()
    nat = len(atoms)
    O_top, O_bot = split_indices(atoms)
    ref = rdir / "ref.pdb"
    write_reference_pdb(atoms, ref)
    def idx(z):
        return ",".join(map(str, (np.argwhere(Z == z).flatten() + 1).tolist()))

    text = f"""
UNITS LENGTH=A ENERGY=eV

fit: FIT_TO_TEMPLATE STRIDE=1 REFERENCE={ref} TYPE=OPTIMAL

Ti: GROUP ATOMS={idx(22)}
C: GROUP  ATOMS={idx(6)}
O_top: GROUP ATOMS={",".join(map(str, O_top.tolist()))}
O_bot: GROUP ATOMS={",".join(map(str, O_bot.tolist()))}

Ow: GROUP ATOMS={nat - 2}
H1: GROUP ATOMS={nat - 1}
H2: GROUP ATOMS={nat}

com_Otop: COM ATOMS=O_top NOPBC
com_w:    COM ATOMS=Ow,H1,H2 NOPBC
d_zw:     DISTANCE ATOMS=com_Otop,com_w COMPONENTS NOPBC

d_OH:     DISTANCE ATOMS=Ow,H1 NOPBC
d_OH2:     DISTANCE ATOMS=Ow,H2 NOPBC
c_H_Otop: COORDINATION GROUPA=H1 GROUPB=O_top R_0=1.2 NOPBC
c_TiO: COORDINATION GROUPA=Ow GROUPB=Ti R_0=2 NLIST NL_CUTOFF=5 NL_STRIDE=20 NOPBC

w_d_OH: UPPER_WALLS ARG=d_OH AT=4.0 KAPPA=10 EXP=2 EPS=0.1
w_d_OH2: UPPER_WALLS ARG=d_OH2 AT=1.3 KAPPA=10 EXP=2 EPS=0.1
w_zw:   UPPER_WALLS ARG=d_zw.z AT=5 KAPPA=1
rho:    CUSTOM ARG=d_zw.x,d_zw.y FUNC=sqrt(x*x+y*y) PERIODIC=NO
w_rho:  UPPER_WALLS ARG=rho AT=10 KAPPA=10 EXP=2 EPS=0.1

opes: {bias} ARG={cvs} PACE=100 BARRIER={barrier} TEMP={temperature} STATE_WFILE={rdir / "STATES"} STATE_WSTRIDE=100

COMMITTOR ARG=d_OH,c_TiO STRIDE={interval_info} BASIN_LL1=3.5,0.7 BASIN_UL1=5,1
COMMITTOR ARG=d_OH STRIDE={interval_info} BASIN_LL1=5 BASIN_UL1=100

PRINT STRIDE={interval_info} ARG=* FILE={rdir / "COLVAR"}
FLUSH STRIDE={interval_info}
"""
    path = rdir / "plumed.dat"
    path.write_text(text)
    return path


def prepare_custom_plumed(src, atoms, rdir, temperature, batch_size):
    """Copy a user-provided PLUMED input to <rdir>/plumed.dat.

    - __RDIR__ is replaced by the absolute path of the run directory (so that
      FILE=, STATE_WFILE=, REFERENCE=... of different calculations do not collide).
    - If the input mentions ref.pdb, the reference for FIT_TO_TEMPLATE is written in rdir
      (flake atoms only: all but the last 3, as in the generated input).
    """
    rdir = Path(rdir).resolve()
    rdir.mkdir(parents=True, exist_ok=True)
    text = Path(src).read_text()

    if not re.search(r"^\s*UNITS\b", text, flags=re.M):
        print(f"WARNING [{src}]: no UNITS line. MD units are eV and Å, "
              f"use 'UNITS LENGTH=A ENERGY=eV'.")
    if "__RDIR__" not in text and batch_size > 1:
        print(f"WARNING [{src}]: no __RDIR__ placeholder. If it uses relative paths "
              f"(COLVAR, STATES, ...), several calculations will write to the same files.")
    for m in re.finditer(r"\bTEMP\s*=\s*([0-9.eE+-]+)", text):
        try:
            if abs(float(m.group(1)) - temperature) > 1e-6:
                print(f"WARNING [{src}]: TEMP={m.group(1)} differs from --temperature={temperature}")
        except ValueError:
            pass

    text = text.replace("__RDIR__", str(rdir))
    if "ref.pdb" in text:
        write_reference_pdb(atoms, rdir / "ref.pdb")
    path = rdir / "plumed.dat"
    path.write_text(text)
    return path


# ----------------------------------------------------------------------------
# One PLUMED instance per system in the batch
# ----------------------------------------------------------------------------
class _PlumedReplica:
    def __init__(self, plumed_dat, log_file, masses, timestep_ps, kT_eV):
        import plumed  # late import: PLUMED is only needed when it is used

        natoms = len(masses)
        p = plumed.Plumed()
        # MD units (MetalUnits): eV, Å, ps, amu -> PLUMED units (kJ/mol, nm, ps)
        p.cmd("setMDEnergyUnits", 96.48533212331002)  # kJ/mol per eV
        p.cmd("setMDLengthUnits", 0.1)  # nm per Å
        p.cmd("setMDTimeUnits", 1.0)  # ps per time unit
        p.cmd("setMDChargeUnits", 1.0)
        p.cmd("setMDMassUnits", 1.0)
        p.cmd("setNatoms", natoms)
        p.cmd("setMDEngine", "torch_sim")
        p.cmd("setTimestep", float(timestep_ps))
        p.cmd("setKbT", float(kT_eV))
        p.cmd("setLogFile", str(log_file))
        p.cmd("setPlumedDat", str(plumed_dat))
        p.cmd("init")
        self.plumed = p
        self.natoms = natoms
        self.masses = np.ascontiguousarray(masses, dtype=np.float64)
        self.pos = np.zeros((natoms, 3))
        self.forces = np.zeros((natoms, 3))
        self.box = np.zeros((3, 3))  # non-periodic system
        self.virial = np.zeros((3, 3))

    def compute(self, step, positions):
        self.pos[:] = positions
        self.forces[:] = 0.0
        self.virial[:] = 0.0
        p = self.plumed
        p.cmd("setStep", int(step))
        p.cmd("setPositions", self.pos)
        p.cmd("setBox", self.box)
        p.cmd("setMasses", self.masses)
        p.cmd("setForces", self.forces)
        p.cmd("setVirial", self.virial)
        p.cmd("calc")
        bias = np.zeros(1)
        p.cmd("getBias", bias)
        return float(bias[0])

    def finalize(self):
        try:
            self.plumed.finalize()
        except Exception:
            pass


class PlumedBiasedModel(ModelInterface):
    """Wraps a torch_sim model and adds the PLUMED bias (energy + forces) to it.

    IMPORTANT: PLUMED is stateful (OPES adds kernels). Each call to forward() counts as
    one MD step, so it must only be called once per step (as the integrators do).
    """

    def __init__(self, base_model, replicas, offsets):
        super().__init__()
        self.base = base_model
        self.replicas = replicas
        self.offsets = offsets  # [0, n0, n0+n1, ...]
        self.step = 0
        # ModelInterface attributes (as the official wrappers do). Check them against your version.
        self._device = base_model.device
        self._dtype = base_model.dtype
        self._compute_forces = True
        self._compute_stress = False
        self._memory_scales_with = getattr(base_model, "memory_scales_with", "n_atoms")
        self.bias_energy = np.zeros(len(replicas))
        self.bias_forces = None

    def forward(self, state, **kwargs):
        out = self.base(state, **kwargs)
        pos = state.positions.detach().cpu().numpy().astype(np.float64)
        bias_f = np.zeros_like(pos)
        bias_e = np.zeros(len(self.replicas))
        for i, rep in enumerate(self.replicas):
            a, b = self.offsets[i], self.offsets[i + 1]
            bias_e[i] = rep.compute(self.step, pos[a:b])
            bias_f[a:b] = rep.forces
        self.step += 1
        self.bias_energy = bias_e
        self.bias_forces = bias_f

        out = dict(out)
        out["energy"] = out["energy"] + torch.as_tensor(
            bias_e, device=out["energy"].device, dtype=out["energy"].dtype
        )
        out["forces"] = out["forces"] + torch.as_tensor(
            bias_f, device=out["forces"].device, dtype=out["forces"].dtype
        )
        return out

    def finalize(self):
        for rep in self.replicas:
            rep.finalize()


def build_biased_model(base_model, state, plumed_files, log_files, timestep_ps, kT_eV):
    natoms = torch.bincount(state.system_idx).tolist()
    offsets = np.concatenate([[0], np.cumsum(natoms)]).astype(int)
    masses = state.masses.detach().cpu().numpy().astype(np.float64)
    replicas = []
    for i, (pd, lf) in enumerate(zip(plumed_files, log_files)):
        a, b = offsets[i], offsets[i + 1]
        replicas.append(_PlumedReplica(pd, lf, masses[a:b], timestep_ps, kT_eV))
    return PlumedBiasedModel(base_model, replicas, offsets)


# ----------------------------------------------------------------------------
# Angular momentum (same as in your torch_sim script)
# ----------------------------------------------------------------------------
def zero_angular_momentum(positions, momenta, masses):
    total_mass = masses.sum()
    com = (masses.unsqueeze(-1) * positions).sum(dim=0) / total_mass
    r = positions - com
    velocities = momenta / masses.unsqueeze(-1)
    L = (masses.unsqueeze(-1) * torch.cross(r, velocities, dim=1)).sum(dim=0)
    r2 = (r**2).sum(dim=1)
    I = torch.zeros(3, 3, dtype=positions.dtype, device=positions.device)
    for a in range(3):
        for b in range(3):
            delta = 1.0 if a == b else 0.0
            I[a, b] = (masses * (delta * r2 - r[:, a] * r[:, b])).sum()
    omega = torch.linalg.solve(I, L)
    v_rot = torch.cross(omega.unsqueeze(0).expand_as(r), r, dim=1)
    return (velocities - v_rot) * masses.unsqueeze(-1)


def load_base_model(args, device):
    if args.franken is not None:
        from franken.calculators.torchsim_inf_wrap import FrankenTorchSimModel

        return FrankenTorchSimModel(args.franken, device=device, dtype=torch.float32)
    from torch_sim.models.mace import MaceModel

    return MaceModel(model=args.mace_path, device=device, dtype=torch.float32, head=args.head)

def write_reference_pdb(atoms, path):
    """Reference for FIT_TO_TEMPLATE: flake atoms only (all but the last 3), original serials."""
    pos = atoms.get_positions()
    sym = atoms.get_chemical_symbols()
    with open(path, "w") as f:
        for i in range(len(atoms) - 3):
            f.write(f"ATOM  {i+1:5d} {sym[i]:<4s} MXN A{1:4d}    "
                    f"{pos[i,0]:8.3f}{pos[i,1]:8.3f}{pos[i,2]:8.3f}{1.0:6.2f}{0.0:6.2f}\n")
        f.write("END\n")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--temperature", type=float, default=300)
    parser.add_argument("--bias", type=str, default="OPES_METAD",
                        help="bias action of the generated PLUMED input (ignored with --plumed_files)")
    parser.add_argument("--barrier", type=float, default=2.0,
                        help="BARRIER of the generated PLUMED input (ignored with --plumed_files)")
    parser.add_argument("--systems", type=str, nargs="+",
                        default=["geometry_H2O.in"])
    parser.add_argument("--nrep", type=int, default=1, help="independent replicas per system")
    parser.add_argument("--cvs", type=str, default="d_OH,c_H_Otop",
                        help="ARG of the generated PLUMED input (ignored with --plumed_files)")
    parser.add_argument("--plumed_files", type=str, nargs="+", default=None,
                        help="custom PLUMED inputs, one per calculation of the batch "
                             "(len(--systems) * --nrep, same order). Default: the script "
                             "writes the input. __RDIR__ is replaced by the run directory.")
    parser.add_argument("--outdir", type=str, default=None,
                        help="root output directory (default: <T>K)")
    parser.add_argument("--overwrite", action="store_true",
                        help="allow using run directories that already exist")
    parser.add_argument("--franken", type=str, default=None)
    parser.add_argument("--mace_path", type=str,
                        default="/home/mallescoll/.franken/gnn_checkpoints/mace/mace-mh-1.model")
    parser.add_argument("--head", type=str, default="oc20_usemppbe")
    parser.add_argument("--timestep_fs", type=float, default=0.5)
    parser.add_argument("--total_ps", type=float, default=10000)
    parser.add_argument("--interval", type=int, default=20, help="steps between outputs")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mass_H", type=float, default=None,
                        help="mass (amu) assigned to H; by default the real one (~1.008)")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    root = Path.cwd() / (args.outdir or f"{int(args.temperature)}K")

    # --- Systems and output directories (one per system/replica)
    # Folder name: <structure stem>_r<k>, with k counted per stem (so it is the replica
    # index when each structure appears once in --systems, and still unique if not).
    atoms_list, names, seen = [], [], {}
    for f in args.systems:
        for _ in range(args.nrep):
            a = read(f)
            a.set_constraint([FixCom()])
            atoms_list.append(a)
            stem = Path(f).stem
            k = seen.get(stem, 0)
            seen[stem] = k + 1
            names.append(f"{stem}_r{k}")
    batch_size = len(atoms_list)
    rdirs = [root / n for n in names]

    # --- Checks before writing anything
    if args.plumed_files is not None:
        if len(args.plumed_files) != batch_size:
            parser.error(
                f"--plumed_files: {len(args.plumed_files)} files given, but the batch has "
                f"{batch_size} calculations ({len(args.systems)} systems x nrep={args.nrep})"
            )
        missing = [p for p in args.plumed_files if not Path(p).is_file()]
        if missing:
            parser.error(f"--plumed_files: file(s) not found: {missing}")
    existing = [str(d) for d in rdirs if d.exists()]
    if existing and not args.overwrite:
        parser.error(
            f"run directories already exist: {existing}. Use --overwrite, another --outdir, "
            f"or remove them."
        )

    # --- PLUMED inputs: generated (default) or copied from the user
    if args.plumed_files is None:
        plumed_files = [
            write_plumed_input(a, d, args.bias, args.cvs, args.barrier, args.temperature, args.interval)
            for a, d in zip(atoms_list, rdirs)
        ]
    else:
        plumed_files = [
            prepare_custom_plumed(src, a, d, args.temperature, batch_size)
            for src, a, d in zip(args.plumed_files, atoms_list, rdirs)
        ]

    # --- Initial state
    timestep = args.timestep_fs / 1000.0  # ps
    n_steps = int(args.total_ps / timestep)
    state = ts.initialize_state(atoms_list, device=device, dtype=torch.float32)
    if args.mass_H is not None:
        # This must be done BEFORE initialize_momenta (velocities depend on the mass).
        # PLUMED gets the masses from state.masses (build_biased_model), so it stays consistent.
        is_H = state.atomic_numbers == 1
        state.masses[is_H] = args.mass_H
        print(f"H mass changed to {args.mass_H} amu ({int(is_H.sum())} atoms)")
    kT = torch.tensor(args.temperature * Units.temperature, device=device, dtype=torch.float32)
    state.momenta = initialize_momenta(
        positions=state.positions, masses=state.masses, kT=kT, system_idx=state.system_idx
    )
    for s in range(batch_size):
        mask = state.system_idx == s
        state.momenta[mask] = zero_angular_momentum(
            state.positions[mask], state.momenta[mask], state.masses[mask]
        )

    # --- Model = MACE + PLUMED bias
    base = load_base_model(args, device)
    model = build_biased_model(
        base, state, plumed_files, [d / "plumed.log" for d in rdirs], timestep, args.temperature * kB
    )

    state = nvt_vrescale_init(state=state, model=model, kT=kT)

    # --- Outputs
    natoms = torch.bincount(state.system_idx)
    log_files = []
    for d in rdirs:
        f = open(d / "ENERGY", "w")
        f.write("# time_ps Epot_eV Ebias_eV Ekin_eV Etot_eV Temp_K Wall_Time_s\n")
        log_files.append(f)
    xyz_files = [d / "traj.xyz" for d in rdirs]
    for x in xyz_files:
        x.unlink(missing_ok=True)

    # torch_sim works in internal units: the timestep must be multiplied by Units.time
    # (as in the official examples: dt = 0.002 * Units.time  # 2 fs). We pass real ps to PLUMED.
    dt = torch.tensor(timestep * Units.time, device=device, dtype=torch.float32)
    print(f"Units.time = {Units.time}, internal dt = {dt.item():.6g} (= {args.timestep_fs} fs)")

    t0 = time.time()
    for step in range(n_steps):
        state = nvt_vrescale_step(state=state, model=model, dt=dt, kT=kT)
        # NOTE: the ASE script used taut = 100 fs. If nvt_vrescale_step accepts a relaxation
        # time (check the signature in your version), set it to 0.1 ps to match.

        if step % args.interval == 0:
            ekin = 0.5 * (state.momenta**2 / state.masses.unsqueeze(-1)).sum(dim=1)
            ek = torch.zeros(batch_size, device=device, dtype=ekin.dtype)
            ek.index_add_(0, state.system_idx, ekin)
            ep_tot = state.energy.reshape(-1)  # MACE + bias
            T = 2.0 * ek / (3.0 * natoms * kB)
            pos_all = state.positions.detach().cpu().numpy()
            frc_all = state.forces.detach().cpu().numpy() - model.bias_forces
            ep_tot_c, ek_c, T_c = ep_tot.cpu().numpy(), ek.cpu().numpy(), T.cpu().numpy()
            offs = model.offsets
            for s in range(batch_size):
                eb = model.bias_energy[s]
                ep = ep_tot_c[s] - eb
                time_ps = (step + 1) * timestep
                log_files[s].write(
                    f"{time_ps:12.6f} {ep:16.8f} {eb:14.8f} {ek_c[s]:14.8f} "
                    f"{ep + eb + ek_c[s]:16.8f} {T_c[s]:10.3f} {time.time() - t0:12.2f}\n"
                )
                log_files[s].flush()
                frame = Atoms(
                    numbers=atoms_list[s].get_atomic_numbers(),
                    positions=pos_all[offs[s]:offs[s + 1]],
                )
                frame.calc = SinglePointCalculator(
                    frame, energy=float(ep), forces=frc_all[offs[s]:offs[s + 1]]
                )
                ase_write(xyz_files[s], frame, format="extxyz", append=True)

    for f in log_files:
        f.close()
    model.finalize()


if __name__ == "__main__":
    main()