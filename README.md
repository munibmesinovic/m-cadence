# M-CADENCE
Code for M-CADENCE. Model, training and evaluation for 5 datasets × 5 seeds. We will be making updates as we prepare the final version so stay tuned!
## install
pip install -r requirements.txt

Python 3.10 to 3.12.
## data
Preprocessed arrays are assumed at `data/<dataset>/processed_seed<seed>/` as numpy arrays `x_*`, `modality_mask_*`, `durations_*`, `events_*` (train, val, and test) and `cuts_*`. `evaluate.py` also reads `data/<dataset>/processed_seed42` for every seed. Features follow the modality order and sizes in `config.yaml`, and column i of `modality_mask` gates the i-th modality listed there. Preprocessing code isn't included. Datasets aren't redistributed.
## train
python train.py --dataset <ds> --seed <seed>

Datasets are eicu, mimic, mcmed, hirid, and hirid_circ. Seeds are 42, 123, 7, 2024, and 99. Settings per dataset are in `config.yaml`. The checkpoint with the lowest validation loss goes to `checkpoints/<ds>_seed<seed>.pt`.
## evaluate
python evaluate.py --dataset <ds> --seed <seed>

Prints test C-td and time-dependent AUC at ≤48 h (≤12 h on MC-MED) after recalibration on the validation fold, and AUPRC.
