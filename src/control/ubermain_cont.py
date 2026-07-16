import os
import multiprocessing as mp
from main import get_args, main_control
import sys
sys.path.append("../..")
from src.multitasking import create_tasks_from_arguments, Argument

results_root = os.environ.get(
    "FMRI_CONTROL_RESULTS_ROOT",
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "results")),
)

cortex = [0, 1, 4, 5, 10, 11, 12, 13, 16, 17, 18,
          19, 20, 21]  # all cortical regions are controlled
subjects_hc = [9001, 9002, 9003, 9004, 9005, 9007, 9008, 9009, 9010, 9011, 9012, 9013, 9015, 9016, 9017, 9018, 9019, 9020, 9022, 9023, 9024, 9025,
               9026, 9027, 9028, 9029, 9030, 9031, 9032, 9033]
subjects_rmdd = [8001, 8002, 8003, 8004, 8005, 8006, 8007, 8008, 8009, 8010, 8011,
                 8012, 8013, 8014, 8015, 8017, 8018, 8019, 8020, 8021, 8022, 8023,
                 8024, 8026, 8027, 8028, 8029, 8030, 8031, 8032]
# grid search
args = [
    Argument('base_path', [results_root]),
    Argument('experiment', ['control_test']),
    Argument(
        'name', ['region_soft/seq_len21/gmm_rest2']),
    Argument('run', list(range(1, 4))),
    Argument('gpu_id', [None]),
    Argument('use_tb', [1]),

    # model
    Argument('model_path', [os.path.join(results_root, "DEP", "final_2", f"{i}_dis_rest2.pkl")
             for i in [9004, 9007, 9013, 9015, 9018, 9019, 9020, 9024, 9026, 9028, 9030, 9031, 9032, 9033,
                       8003, 8004, 8006, 8011, 8012, 8013, 8014, 8015, 8020, 8021, 8023, 8028, 8029, 8031, 8032]
    ], ""),
    Argument('save_step', [500]),
    Argument('load_criterium', ['Loss/test_x']),
    # 0, 1, or "state"
    Argument('goal', [1]),
    Argument('load_max_min', ['min']),
    # if float, then dim_cont = dim_x*dim_cont
    Argument('dim_cont', [17]),
    Argument('cont_regions', [[2, 3], [8, 9], [18, 19], [4, 5], [20, 21], [
             12, 13], [10, 11], [6, 7], [0, 1], [14, 15], [16, 17]], ""),
    Argument('control_model', ['nonlinear']),
    # Argument('cont_regions', [cortex], ""),
    # loss weights
    # [7.2e-05, 0.1, 0.189755, 0.379509, 0.569264, 0.75974, 0.949495, 1.13925, 1.329004, 1.708514, 2.088745, 2.658009, 2.847763, 3.03824, 3.417749]
    Argument('lambda_reg_l2', [0.1]),

    # BPTT
    Argument('optimizer', ["RAdam"]),
    Argument('learning_rate', [0.01]),
    Argument('lr_decay', [1]),
    Argument('epochs', [30000]),
    Argument('batch_size', [256]),
    Argument('seq_len', [21]),
]

n_proc_per_gpu = 5
n_cpu = 10
chunksize = 1

#  get default arguments from main if not specified
default_args = get_args()
for arg in vars(default_args):
    if arg not in [a.name for a in args]:
        args.append(Argument(arg, [getattr(default_args, arg)]))

tasks, n_cpu = create_tasks_from_arguments(
    args, n_proc_per_gpu=n_proc_per_gpu, n_cpu=n_cpu)

# start runs
with mp.Pool(n_cpu) as pool:
    results = pool.imap_unordered(
        main_control, tasks, chunksize=chunksize)  # imap_async
    for r in results:
        sys.stdout.flush()
