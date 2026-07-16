import subprocess
import numpy as np
import itertools
import argparse
import logging
import re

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


def distribute_tasks_across_gpus(tasks: list[dict],
                                 n_proc_per_gpu: int,
                                 n_cpu: int) -> list[dict]:
    '''
    Checks current GPU utilization of the machine,
    picks out idle devices and distributes them
    across tasks.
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

    # distribute devices across tasks
    new_tasks = []
    idx = 0
    for task in tasks:
        task.gpu_id = device_distribution[idx]
        new_tasks.append(task)
        idx += 1
        if idx == n_cpu:
            idx = 0
    return new_tasks, n_cpu


def create_tasks_from_arguments(args: list[Argument],
                                n_proc_per_gpu: int,
                                n_cpu: int) -> list[dict]:

    tasks = []
    # find all combinations of arguments
    for values in itertools.product(*[arg.values for arg in args]):
        add_to_name = "/"
        parser = argparse.ArgumentParser(description="RNN Training")
        for arg, value in zip(args, values):
            parser.add_argument('--' + arg.name, type=str, default=value)
            if arg.add_to_name_as is not None:
                add_to_name += f"{arg.add_to_name_as}{value}_"
            if arg.name == "gpu_id":
                gpu_id = arg.values[0]
        task = parser.parse_args()
        task.name += add_to_name
        tasks.append(task)

    if gpu_id is None:
        # distribute tasks across free GPUs
        tasks, n_cpu = distribute_tasks_across_gpus(tasks,
                                                    n_proc_per_gpu,
                                                    n_cpu)
    return tasks, n_cpu