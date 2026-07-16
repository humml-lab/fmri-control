import os
import sys
import subprocess
import numpy as np
import itertools
import argparse
import re
import optuna
import multiprocessing as mp
sys.path.append(os.path.abspath(
    os.path.join(os.path.dirname(__file__), '../../')))
from src.hyperparameter_search.optuna_worker import run_optuna_subprocess
from src.rnn.main import main_rnn, get_args


def get_current_gpu_utilization():
    """
    From: https://discuss.pytorch.org/t/access-gpu-memory-usage-in-pytorch/3192/3
    Get the current gpu usage.

    Returns
    -------
    usage: dict
        Keys are device ids as integers.
        Values are GPU utilization in %.
    """
    result = subprocess.check_output(
        [
            'nvidia-smi', '--query-gpu=utilization.gpu,memory.total,memory.used',
            '--format=csv,nounits,noheader'
        ], encoding='utf-8'
    )

    # Convert lines into a dictionary
    gpu_util = [int(re.findall(r'[0-9]+', x)[0]) /
                100 for x in result.split('\n')[:-1]]
    gpu_memory_used = [int(re.findall(r'[0-9]+', x)[2]) /
                       int(re.findall(r'[0-9]+', x)[1]) for x in result.split('\n')[:-1]]
    return zip(range(len(gpu_util)), gpu_util, gpu_memory_used)


class Argument:
    def __init__(self, name, values, add_to_name_as=None):
        self.name = name
        self.values = values
        self.add_to_name_as = add_to_name_as
        if len(values) > 1 and name != 'run':
            assert add_to_name_as is not None, 'specify a name addition for argument {}, as it has multiple values'.format(
                name)


def get_gpu_device_distribution(n_proc_per_gpu: int,
                                n_cpu: int) -> tuple[np.ndarray, int]:
    '''
    Checks current GPU utilization of the machine,
    picks out idle devices.
    '''
    gpu_stats = get_current_gpu_utilization()
    # filter device ids of unused GPUs
    device_ids = []
    for id_, util, memory_used in gpu_stats:
        if util < 0.1 and memory_used < 0.5:
            device_ids.append(id_)

    if not device_ids:
        raise RuntimeError("All GPUs of the machine are in use!")

    # check if there are too many parallel processes spawned by user
    # compared to available GPUs
    device_distribution = np.repeat(device_ids, min(n_cpu, n_proc_per_gpu))
    if len(device_ids) * n_proc_per_gpu < n_cpu:
        print("There are not enough GPU Resources available to spawn "
              f"{n_cpu} processes. Reducing number of parallel runs "
              f"to {device_distribution.size}.")
        n_cpu = device_distribution.size

    print("GPUs used are: {}".format(device_distribution))
    return device_distribution, n_cpu


def create_tasks_from_arguments(args: dict,
                                n_proc_per_gpu: int,
                                n_cpu: int) -> list[dict]:

    tasks = []
    # find all combinations of arguments
    for values in itertools.product(*[arg.values if isinstance(arg, Argument) else [arg] for arg in args.values()]):
        add_to_name = "/"
        parser = argparse.ArgumentParser(description="RNN Training")
        for arg, value in zip(args, values):
            parser.add_argument('--' + arg, type=str, default=value)
            if isinstance(args[arg], Argument) and arg != 'run':
                add_to_name += f"{args[arg].add_to_name_as}{value}_"
        task = parser.parse_args()
        task.name += add_to_name[:-1]
        tasks.append(task)

    if args["gpu_id"] is None:
        # distribute tasks across free GPUs
        device_distribution, n_cpu = get_gpu_device_distribution(n_proc_per_gpu,
                                                                 n_cpu)
        # distribute devices across tasks
        new_tasks = []
        idx = 0
        for task in tasks:
            task.gpu_id = device_distribution[idx]
            new_tasks.append(task)
            idx += 1
            if idx == n_cpu:
                idx = 0
    else:
        new_tasks = tasks
    return new_tasks, n_cpu


def run_multitasking(args: dict,
                     n_proc_per_gpu: int,
                     n_cpu: int,
                     chunksize: int,
                     use_optuna: bool,
                     num_optuna_trials):

    #  get default arguments from main if not specified
    default_args = get_args()
    for arg in vars(default_args):
        if arg not in args.keys():
            args[arg] = getattr(default_args, arg)

    tasks, n_cpu = create_tasks_from_arguments(
            args, n_proc_per_gpu=n_proc_per_gpu, n_cpu=n_cpu)
    
    # perform gridsearch, tasks should then not contain any SearchSpace objects
    if not use_optuna:

        # start runs
        with mp.Pool(n_cpu) as pool:
            results = pool.map_async(main_rnn, tasks, chunksize=chunksize)
            results.get()

    # perform bayesian optimization with optuna
    else:
        n_trials = num_optuna_trials // n_cpu
        study_name = 'optuna_study.db'

        for args_subprocess in tasks:
            os.makedirs(os.path.join(
                args_subprocess.base_path, args_subprocess.experiment, args_subprocess.name), exist_ok=True)
            optuna.create_study(
                storage=f"sqlite:///{os.path.join(args_subprocess.base_path, args_subprocess.experiment, args_subprocess.name, study_name)}",
                pruner=optuna.pruners.MedianPruner(
                    n_startup_trials=5, n_warmup_steps=5, 
                ),
                study_name=study_name,
                load_if_exists=True,
                direction="minimize",
            )


            pool = mp.Pool(n_cpu)
            pool.starmap_async(run_optuna_subprocess,
                            [(args_subprocess,
                                study_name,
                                n_trials)
                                for _ in range(n_cpu)],
                            chunksize=chunksize)
            pool.close()
            pool.join()
