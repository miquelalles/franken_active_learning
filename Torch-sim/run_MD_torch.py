import glob
import torch
import torch_sim as ts
from ase import Atoms
from ase.io import read
from ase.io import write as ase_write
from ase.units import kB
from ase.constraints import FixCom
from torch_sim.units import MetalUnits as Units
from torch_sim.integrators.md import initialize_momenta
from torch_sim.integrators.nvt import nvt_vrescale_init, nvt_vrescale_step
from franken.calculators.torchsim_inf_wrap import FrankenTorchSimModel

def zero_angular_momentum(positions, momenta, masses):
    total_mass = masses.sum()
    com = (masses.unsqueeze(-1) * positions).sum(dim=0) / total_mass
    r = positions - com
    velocities = momenta / masses.unsqueeze(-1)
    L = (masses.unsqueeze(-1) * torch.cross(r, velocities, dim=1)).sum(dim=0)
    r2 = (r ** 2).sum(dim=1)
    I = torch.zeros(3, 3, dtype=positions.dtype, device=positions.device)
    for a in range(3):
        for b in range(3):
            delta = 1.0 if a == b else 0.0
            I[a, b] = (masses * (delta * r2 - r[:, a] * r[:, b])).sum()
    omega = torch.linalg.solve(I, L)
    v_rot = torch.cross(omega.unsqueeze(0).expand_as(r), r, dim=1)
    return (velocities - v_rot) * masses.unsqueeze(-1)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

mace_model = FrankenTorchSimModel(
    glob.glob("best_ckpt.pt")[0],  ### Path of your franken model
    device=device,
    dtype=torch.float32,
)

atoms = read("geometry.in")  ##Initial structure
atoms.set_constraint([FixCom()])

n_steps = 1000000
timestep = 0.001   # ps
timestep = timestep * Units.time
temperature_K = 300
freq = 10
flush_every = 10000

#Initialize momenta and set it to 0

state = ts.initialize_state(atoms, device=device, dtype=torch.float32)
kT = torch.tensor(temperature_K * Units.temperature, device=device, dtype=torch.float32)
state.momenta = initialize_momenta(
    positions=state.positions,
    masses=state.masses,
    kT=kT,
    system_idx=state.system_idx
    )

state.momenta = zero_angular_momentum(state.positions, state.momenta, state.masses)

#Initialize Nose-Hover without changing the momentum

state = nvt_vrescale_init(
    state=state,
    model=mace_model,
    kT=kT,
)

#Set variables for the constant output

natoms = len(atoms)
xyz_filename = "md_nvt_300K.xyz"
frame_buffer = []

log_file = open("md.log", "w")
log_file.write("Step    Etot/N[eV]   Epot/N[eV]   Ekin/N[eV]   T[K]\n")


#Loop for the actual Nose-Hover dynamics

for step in range(n_steps):
    state = nvt_vrescale_step(state=state, model=mace_model, dt=timestep, kT=kT) #Actual step of the MD

    if step % freq == 0: #Output data every freq
        ekin = 0.5 * (state.momenta**2 / state.masses.unsqueeze(-1)).sum()
        ek = ekin.item()
        ep = state.energy.reshape(-1)[0].item()
        T = 2.0 * ek / (3.0 * natoms * kB)

        log_file.write(
            f"{step:6d} {(ep + ek) / natoms:12.6f} {ep / natoms:12.6f} "
            f"{ek / natoms:12.6f} {T:9.1f}\n"
        )
        log_file.flush()
        
        frame = Atoms(
            numbers=atoms.get_atomic_numbers(),
            positions=state.positions.detach().cpu().numpy(),
            cell=atoms.get_cell(),
            pbc=atoms.get_pbc(),
        )
        frame.arrays["momenta"] = state.momenta.detach().cpu().numpy()
        frame.arrays["forces"] = state.forces.detach().cpu().numpy()
        frame.info["energy"] = float(state.energy.reshape(-1)[0].item())
        frame_buffer.append(frame)

    if step % flush_every == 0 and step > 0 and frame_buffer:
        ase_write(xyz_filename, frame_buffer, append=True)
        frame_buffer = []

if frame_buffer:
    ase_write(xyz_filename, frame_buffer, append=True)

log_file.close()
