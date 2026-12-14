# Active Learning with franken and DEAL + MD with torch-sim and OPES/PLUMED

This repository contains the inputs and a basic explanation of how to perform an **active learning cycle** with **franken** and **DEAL**. It also contains the inputs needed to run **biased and non-biased MD simulations** using **torch-sim**, in combination with **OPES/PLUMED**.

> **Note:** all the scripts in this repository are meant to be run as **submission scripts (`sbatch`) on Franklin**. Adapt them (partitions, modules, paths) if you use a different cluster.
>
> Every folder contains a file called `script`, which is submitted from inside its folder, e.g.:
>
> ```bash
> cd franken
> sbatch script
> ```
>
> Paths inside the scripts (e.g. `REPO_DIR`, the PLUMED `sourceme.sh`, the MACE model path in the biased MD) point to Franklin and must be adapted to your own system.

## Table of contents

- [Repository structure](#repository-structure)
- [Requirements](#requirements)
- [Format of the structure files](#format-of-the-structure-files)
- [franken](#franken)
- [DEAL](#deal)
- [MD](#md)
  - [Non-biased MD](#non-biased-md)
  - [Biased MD](#biased-md)
- [General information and recommendations](#general-information-and-recommendations)
- [Acknowledgments](#acknowledgments)
- [Author](#author)
- [License](#license)

---

## Repository structure

```text
franken_active_learning/
├── README.md
├── LICENSE
├── active_learning_cycle.svg      # diagram of the active learning cycle
├── environment_deal.yml           # environment used for DEAL
├── environment_franken_sim.yml    # environment used for franken and torch-sim
├── franken/
│   ├── script                     # franken training
│   ├── deal_selected_14.xyz       # example training set
│   └── Ti2CO2_90_val.xyz          # example validation set
├── Deal/
│   ├── script                     # DEAL selection
│   ├── input.yaml                 # DEAL / GP parameters
│   ├── deal_input.xyz             # all-around selection input
│   └── deal_input_restart.xyz     # restart (forced) selection input
├── Torch-sim/                     # non-biased MD
│   ├── script
│   ├── run_MD_torch.py
│   ├── geometry.in                # initial structure
│   └── best_ckpt.pt               # franken model
└── Torch-sim_Biased/              # biased MD (OPES/PLUMED)
    ├── script
    ├── md_plumed_torchsim.py
    ├── geometry_H2O.in            # initial structure
    └── best_ckpt.pt               # franken model
```

---

## Requirements

### Notes on the packages

- **Python 3.12 or above** is needed to run torch-sim.
- Make sure that the **PyTorch** and **CUDA** versions are the correct ones for your cluster.
- **DEAL** must be installed locally using the `forced-restart-seeding` branch (tested on 12-12-2026).
- **PLUMED** must be compiled locally with the **OPES module enabled**. The Python installation must point to that kernel by adding the following line to the submission script (`sbatch`):

  ```bash
  export PLUMED_KERNEL="<path>/plumed2/src/lib/libplumedKernel.so"
  ```

  Alternatively, source the `sourceme.sh` file of your PLUMED installation, as done in `Torch-sim_Biased/script`.

### Versions of the most important packages

| Package | Version |
|---|---|
| python | 3.12 |
| [ase](https://gitlab.com/ase/ase) | 3.29 |
| [mace-torch](https://github.com/ACEsuit/mace) | 0.3.16 |
| [plumed](https://github.com/plumed/plumed2) | 2.9.2 |
| [pyplumed](https://pypi.org/project/plumed/) | 2.9.2 |
| [franken](https://github.com/CSML-IIT-UCL/franken) | 0.8.0 (originally version 0.7.0, branch `fix/calc_dtype`; the fix is included in 0.8.0) |
| [torch-sim-atomistic](https://github.com/TorchSim/torch-sim) | 0.6.2 |
| [deal](https://github.com/luigibonati/DEAL) | 3.0.0 (`forced-restart-seeding` branch) |

### Environments

The files `environment_deal.yml` and `environment_franken_sim.yml` replicate the environments used for this work on Franklin. However, a **clean installation is recommended**.

---

## Format of the structure files

All the `.xyz` files used in this repository (training and validation sets, DEAL inputs and outputs) must contain, for every structure:

- the **atom types**,
- the **positions**,
- the **forces**, and
- the **energy**.

For the DEAL restart (see [DEAL](#deal)), the files must **also include the list of atoms selected for the GP** (the `target_atoms` entry in the header of each frame), i.e. the target atoms preselected in a previous DEAL selection.

---

## franken

The `franken` folder contains the script and inputs needed to run a **training on a multi-core, multi-GPU environment**, using the `mace/mh-1` model as a backbone. Any other model supported by franken can be used instead. The models are downloaded and saved in the franken installation folder.

Only **three changes** are needed to perform an actual training:

1. Change `REPO_DIR` to point to your actual franken repository.
2. Change `val-path` to the validation set for the training.
3. Change `train-path` to the training set for the training.

In the provided example, the training set is `deal_selected_14.xyz` and the validation set is `Ti2CO2_90_val.xyz`.

The script creates a folder with the results and **only saves the best model**. Alternatively, all parameters can be changed according to the franken documentation: <https://franken.readthedocs.io>.

---

## DEAL

The `Deal` folder contains all the files and scripts needed to perform a **DEAL selection** of the given structures.

The `script` runs `deal --file deal_input.xyz -c input.yaml`, where `input.yaml` contains the DEAL and GP parameters (threshold, descriptors, cutoff, etc.). The selected structures are written to `deal_selected.xyz`.

Two examples of input files are provided:

| File | Description |
|---|---|
| `deal_input.xyz` | **All-around** DEAL selection: the GP model is created on the first structure and evolves from there. |
| `deal_input_restart.xyz` | DEAL selection that **forces some structures into the GP**. The structures selected at the start carry the tag `deal_force_update=True` (written as `deal_force_update=T` in the `.xyz` header) and must contain the target atoms preselected in a previous DEAL selection. |

### Forcing the update from a previous selection

For a given DEAL-selected output `.xyz`, the update can be forced in Python as:

```python
from ase.io import read, write

structures = read("deal_selected_14.xyz", index=":")
for atoms in structures:
    atoms.info["deal_force_update"] = True
write("deal_selected_restart_14.xyz", structures)
```

Next, an MD trajectory can be **concatenated** to the file, so that DEAL first selects the forced frames and then continues with the MD frames:

```bash
cat deal_selected_restart_14.xyz md_structures.xyz > deal_input.xyz
```

---

## MD

### Non-biased MD

This folder contains the Python and Bash scripts to run an MD with **torch-sim** using a **franken model**.

torch-sim allows **batch parallelization on a single GPU**. The number of calculations that can run at the same time depends on the GPU memory.

The simulation parameters in the provided script are **quite standard**, but all of them can be modified following the [torch-sim documentation](https://github.com/TorchSim/torch-sim).

- **Folder:** `Torch-sim`. It runs `run_MD_torch.py`, which reads the initial structure `geometry.in` and the franken model `best_ckpt.pt` from the same folder.
- **Default settings:** NVT with a velocity-rescaling thermostat at 300 K, 1 fs timestep and 1,000,000 steps. The values `n_steps`, `timestep`, `temperature_K` and `freq` (output frequency, every 10 steps) can be edited at the top of the script.
- **Output:** `md_nvt_300K.xyz` (positions, momenta, forces and energy of each saved frame) and `md.log` (total, potential and kinetic energy per atom, and temperature).

### Biased MD

This folder contains the Python and Bash scripts to run an MD with **torch-sim** coupled to **PLUMED**.

The Python script **automatically creates all the folders and inputs** needed by PLUMED. Some parameters (e.g. franken model, timestep, barrier) can be defined in the Bash script, without modifying the Python script.

- **Folder:** `Torch-sim_Biased`. The `script` runs `md_plumed_torchsim.py` with command-line options, for example:

  ```bash
  python md_plumed_torchsim.py --mass_H 2.0 --cvs d_OH --franken best_ckpt.pt
  ```

- **Main options:**

  | Option | Description | Default |
  |---|---|---|
  | `--franken` | franken model (checkpoint) | none |
  | `--systems` | initial structure(s) | `geometry_H2O.in` |
  | `--nrep` | independent replicas per system | 1 |
  | `--cvs` | collective variables used by the bias | `d_OH,c_H_Otop` |
  | `--bias` | PLUMED bias | `OPES_METAD_EXPLORE` |
  | `--barrier` | OPES barrier | 1.5 |
  | `--temperature` | temperature (K) | 300 |
  | `--timestep_fs` | timestep (fs) | 0.5 |
  | `--total_ps` | total simulation time (ps) | 1000 |
  | `--interval` | steps between outputs | 20 |
  | `--mass_H` | mass assigned to H (amu) | real mass |
  | `--mace_path` | MACE backbone model | path on Franklin (adapt it) |
  | `--seed` | random seed | 0 |

- **Output:** one folder per system and replica (inside `<temperature>K_explore`, or `<temperature>K_metad` when `OPES_METAD` is used), containing the generated `plumed.dat`, `ref.pdb`, `COLVAR`, `STATES` and `plumed.log`.
- **Atom order:** the PLUMED input is built for a water molecule on an MXene flake. The structure file must list the atoms in this order: Ti/C, top-face O, bottom-face O and, last, the water molecule (O, H, H).

---

## General information and recommendations

For the actual active learning cycle, the recommendation is to use **nested (recursive) folders** in order not to replicate data. Each step lives inside the previous one, and the **recalculation of DFT energies and forces** is done in a folder called `DFT` created inside `Deal`. Any DFT code can be used for this step (e.g. FHI-aims, Quantum ESPRESSO, CP2K, VASP).

![Active learning cycle](active_learning_cycle.svg)

### Advantage of the nested folders

Working with recursive folders lets you **reuse the same scripts in every iteration without modifying them**. Relative paths can be used to select the model trained in the previous step, for example:

```bash
../run_*/best_ckpt.pt
```

When a franken training is run, it creates an output folder called `run_<number>` (e.g. `run_340923`), where the number is assigned automatically when the calculation is launched. The wildcard `run_*` accesses this folder without knowing its number, so the path above always points to the **best checkpoint of the previous franken training**, and the scripts work unchanged at each level of the cycle.

This also means that you can **submit a single script that runs the franken training and, as soon as it finishes, automatically runs the MD** with the newly trained model, without having to edit any path in between.

### Important: handling the structures after the DEAL selection

After each DEAL selection, **only the newly selected structures** must be extracted, recalculated with DFT, and then **appended to the structures used for the previous franken training**. The resulting dataset is the one used to train the next franken model.

---

## Acknowledgments

I would like to thank all the members of the **Parrinello Group** at the **Italian Institute of Technology (IIT), Genova**, and especially **Dr. Luigi Bonati**.

---

## Author

**Miquel Allés Coll**

## License

This project is licensed under the **MIT** license. See the [LICENSE](LICENSE) file for details.