import sys
import os
sys.path.append(os.path.abspath(
    os.path.join(os.path.dirname(__file__), '../../')))
from src.hyperparameter_search.search_space.search_space import SearchSpace
from src.hyperparameter_search.search_space.optuna_search_space import OptunaSearchSpace
from src.hyperparameter_search.multitasking import run_multitasking, Argument

results_root = os.environ.get(
    "FMRI_CONTROL_RESULTS_ROOT",
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "results")),
)

subjects_rmdd = [8001, 8002, 8003, 8004, 8005, 8006, 8007, 8008, 8009, 8010, 8011,
                 8012, 8013, 8014, 8015, 8017, 8018, 8019, 8020, 8021, 8022, 8023,
                 8024, 8026, 8027, 8028, 8029, 8030, 8031, 8032]
subjects_hc = [9001, 9002, 9003, 9004, 9005, 9007, 9008, 9009, 9010, 9011, 9012, 9013, 9015, 9016, 9017, 9018, 9019, 9020, 9022, 9023, 9024, 9025,
               9026, 9027, 9028, 9029, 9030, 9031, 9032, 9033]

use_optuna = False
num_optuna_trials = 60

args = {
    "base_path": results_root,
    "experiment": "DEP_test",
    "name": "rest_ind",
    "run": Argument("run", [1], ""),
    "gpu_id": -1, # -1: cpu, None: auto assign, 0,1,...: specific gpu
    "use_tb": 1,
    "data_path": Argument("data_path", ["data/{}_rest_ind_.pkl".format(
        i) for i in [9004, 9007, 9013, 9015, 9018, 9019, 9020, 9024, 9026, 9028, 9030, 9031,
                     9032, 9033, 8003, 8004, 8006, 8011, 8012, 8013, 8014, 8015, 8020, 8021, 8023, 8028, 8029, 8031, 8032]], ""),
    "inputs_path": None,
    "artifacts_path": None,
    "train_test_split": 0.75,
    "save_step": 100,
    "latent_model": "clshPLRNN",
    "dim_latent": 1.0,
    "dim_hidden": 22,
    "observation_model": "Linear",
    "lambda_obs_model": 0.5,
    "lambda_reg": [0.02,
                   0.02,
                   0.006,
                   0.009,
                   0.0001,
                   0],
    "lambda_z": 1,
    "alpha_start": 0.04,
    "alpha_end": 0.000180,
    "optimizer": "Adam",
    "learning_rate": 0.0034,
    "lr_decay": 0.7,
    "epochs": 50000,
    "batch_size": 256,
    "batches_per_epoch": 1,
    "seq_len": 40,
}

n_proc_per_gpu = 5
n_cpu = 1
chunksize = 1

run_multitasking(args,
                 n_proc_per_gpu,
                 n_cpu,
                 chunksize,
                 use_optuna,
                 num_optuna_trials)
