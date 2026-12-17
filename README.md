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
 
By default, the Python script **automatically creates all the folders and inputs** needed by PLUMED. Alternatively, you can provide **your own PLUMED inputs** (one per calculation, see [Custom PLUMED inputs](#custom-plumed-inputs)). Some parameters (e.g. franken model, timestep, barrier) can be defined in the Bash script, without modifying the Python script.
 
- **Folder:** `Torch-sim_Biased`. The `script` runs `md_plumed_torchsim.py` with command-line options, for example:
 
  ```
  python md_plumed_torchsim.py --mass_H 2.0 --cvs d_OH --franken best_ckpt.pt
  ```
 
- **Main options:**
 
  | Option            | Description                                                                          | Default                     |
  | ----------------- | ------------------------------------------------------------------------------------ | --------------------------- |
  | `--franken`       | franken model (checkpoint)                                                           | none                        |
  | `--systems`       | initial structure(s)                                                                 | `geometry_H2O.in`           |
  | `--nrep`          | independent replicas per system                                                      | 1                           |
  | `--plumed_files`  | custom PLUMED inputs, one per calculation (see below)                                | none (inputs are generated) |
  | `--cvs`           | collective variables used by the bias (generated input only)                         | `d_OH,c_H_Otop`             |
  | `--bias`          | PLUMED bias (generated input only)                                                   | `OPES_METAD`                |
  | `--barrier`       | OPES barrier (generated input only)                                                  | 2.0                         |
  | `--temperature`   | temperature (K)                                                                      | 300                         |
  | `--timestep_fs`   | timestep (fs)                                                                        | 0.5                         |
  | `--total_ps`      | total simulation time (ps)                                                           | 10000                       |
  | `--interval`      | steps between outputs                                                                | 20                          |
  | `--mass_H`        | mass assigned to H (amu)                                                             | real mass                   |
  | `--outdir`        | root output folder                                                                   | `<temperature>K`            |
  | `--overwrite`     | allow using run folders that already exist                                           | off                         |
  | `--mace_path`     | MACE backbone model                                                                  | path on Franklin (adapt it) |
  | `--seed`          | random seed                                                                          | 0                           |
 
- **Batch calculations:** every structure in `--systems` is run `--nrep` times, and all the calculations are propagated together in a single batch, each one with its own PLUMED instance. Note that the batch shares one GPU: if a single system already saturates it (e.g. a few hundred atoms with a large backbone), the total number of steps per hour does not increase with the batch size.
 
- **Output:** a root folder `<temperature>K` (or the one given with `--outdir`) containing **one folder per calculation**, named `<structure name>_r<k>` (e.g. `geometry_H2O_r0`; `k` is counted per structure name). Each folder contains:
  - `plumed.dat`: the PLUMED input actually used (generated, or copied from your file).
  - `ref.pdb`: reference for `FIT_TO_TEMPLATE` (always written for generated inputs; for custom inputs, only if they mention `ref.pdb`).
  - `COLVAR`, `STATES` and `plumed.log`: PLUMED outputs (the names of `COLVAR` and `STATES` are those set in `plumed.dat`).
  - `ENERGY`: time, potential, bias, kinetic and total energy, temperature and wall time.
  - `traj.xyz`: trajectory with energy and forces (without the bias).
 
  If a run folder already exists, the script stops, so previous results are not overwritten by mistake. Use `--overwrite`, a different `--outdir`, or remove the folder.
 
- **Atom order (generated input only):** the generated PLUMED input is built for a water molecule on an MXene flake. The structure file must list the atoms in this order: Ti/C, top-face O, bottom-face O and, last, the water molecule (O, H, H). Custom inputs have no such requirement: the atom indices are the ones you write.
 
#### Custom PLUMED inputs
 
With `--plumed_files` you can use a different PLUMED input for each calculation, for example different collective variables, walls or bias parameters.
 
```
python md_plumed_torchsim.py --franken best_ckpt.pt \
    --systems geometry_A.in geometry_B.in --nrep 2 \
    --plumed_files plumed_A0.dat plumed_A1.dat plumed_B0.dat plumed_B1.dat
```
 
- The **number of files must be equal to the number of calculations** in the batch (`number of --systems` × `--nrep`), otherwise the script stops. The files are assigned **by position**, in the same order as the calculations (structure by structure, replica by replica): in the example above, `geometry_A_r0`, `geometry_A_r1`, `geometry_B_r0`, `geometry_B_r1`. The file names themselves are free.
- Each file is copied to `<run folder>/plumed.dat`. Your original files are not modified.
- Wherever you write **`__RDIR__`** in the input, the script replaces it with the absolute path of the folder of that calculation. Use it for every file that PLUMED reads or writes, so the calculations do not overwrite each other:
 
  ```
  UNITS LENGTH=A ENERGY=eV
 
  fit:  FIT_TO_TEMPLATE STRIDE=1 REFERENCE=__RDIR__/ref.pdb TYPE=OPTIMAL
  ...
  opes: OPES_METAD ARG=d_OH PACE=100 BARRIER=2.0 TEMP=300 STATE_WFILE=__RDIR__/STATES STATE_WSTRIDE=100
 
  PRINT STRIDE=20 ARG=* FILE=__RDIR__/COLVAR
  FLUSH STRIDE=20
  ```
 
- Keep the line `UNITS LENGTH=A ENERGY=eV`: the MD runs in eV and Å.
- The `--cvs`, `--bias` and `--barrier` options are ignored. `TEMP` in the PLUMED input is **not** taken from `--temperature`: set it in your file (the script prints a warning if they differ).
- If `--plumed_files` is not given, the script generates the input as described above.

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