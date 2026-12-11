# Active Learning with franken and DEAL + MD with torch-sim and OPES/PLUMED

This repository contains the inputs and a basic explanation of how to perform an **active learning cycle** with **franken** and **DEAL**. It also contains the inputs needed to run **biased and non-biased MD simulations** using **torch-sim**, in combination with **OPES/PLUMED**.

> **Note:** all the scripts in this repository are meant to be run as **submission scripts (`sbatch`) on Franklin**. Adapt them (partitions, modules, paths) if you use a different cluster.

## Table of contents

- [Requirements](#requirements)
- [franken](#franken)
- [DEAL](#deal)
- [MD](#md)
  - [Non-biased MD](#non-biased-md)
  - [Biased MD](#biased-md)
- [General information and recommendations](#general-information-and-recommendations)
- [Author](#author)
- [License](#license)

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
| ase | 3.29 |
| mace-torch | 0.3.16 |
| plumed | 2.9.2 |
| pyplumed | 2.9.2 |
| franken | 0.8.0 (originally version 0.7.0, branch `fix/calc_dtype`; the fix is included in 0.8.0) |
| torch-sim-atomistic | 0.6.2 |
| deal | 3.0.0 (`forced-restart-seeding` branch) |

### Environments

The files `environment_deal.yml` and `environment_franken_sim.yml` replicate the environments used for this work on Franklin. However, a **clean installation is recommended**.

---

## franken

The `franken` folder contains the script and inputs needed to run a **training on a multi-core, multi-GPU environment**, using the `mace/mh-1` model as a backbone. Any other model supported by franken can be used instead. The models are downloaded and saved in the franken installation folder.

Only **three changes** are needed to perform an actual training:

1. Change `REPO_DIR` to point to your actual franken repository.
2. Change `val-path` to the validation set for the training.
3. Change `train-path` to the training set for the training.

The script creates a folder with the results and **only saves the best model**. Alternatively, all parameters can be changed according to the franken documentation: <https://franken.readthedocs.io>.

---

## DEAL

The `Deal` folder contains all the files and scripts needed to perform a **DEAL selection** of the given structures.

Two examples of input files are provided:

| File | Description |
|---|---|
| `deal_input.xyz` | **All-around** DEAL selection: the GP model is created on the first structure and evolves from there. |
| `deal_input_restart.xyz` | DEAL selection that **forces some structures into the GP**. The structures selected at the start carry the tag `deal_force_update=True` and must contain the target atoms preselected in a previous DEAL selection. |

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

### Biased MD

This folder contains the Python and Bash scripts to run an MD with **torch-sim** coupled to **PLUMED**.

The Python script **automatically creates all the folders and inputs** needed by PLUMED. Some parameters (e.g. franken model, timestep, barrier) can be defined in the Bash script, without modifying the Python script.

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

## Author

**Miquel Allés** — miquelalles8@gmail.com

## License

This project is licensed under the **MIT** license. See the [LICENSE](LICENSE) file for details.