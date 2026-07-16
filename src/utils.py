import os
from tensorboardX import SummaryWriter
import torch as tc
import pickle
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import numpy as np
from argparse import Namespace


def get_device(device_id: int) -> tc.device:
    if device_id == -1:
        device = tc.device('cpu')
    else:
        assert tc.cuda.is_available(), 'CUDA is not available'
        device = tc.device('cuda:{}'.format(device_id))
    return device


def create_run_path(trial_path: str) -> str:
    """increase by one each run, if none exists start at '000' """
    run_nrs = get_runs(trial_path)
    if not run_nrs:
        run_nrs = ['000']
    run = str(int(max(run_nrs)) + 1).zfill(3)
    run_dir = os.path.join(trial_path, run)
    return run_dir


def create_savepath(args: Namespace) -> str:
    save_path = os.path.join(args.base_path, args.experiment)
    make_dir(save_path)
    trial_path = os.path.join(save_path, args.name)
    make_dir(trial_path)
    if args.run is None:
        run_path = create_run_path(trial_path)
    else:
        run_path = os.path.join(trial_path, str(args.run).zfill(3))
    make_dir(run_path)
    return run_path


def get_runs(trial_path: str) -> list[str]:
    run_nrs = list(os.walk(trial_path))[0][1]
    run_nrs = [r[0:3] for r in run_nrs]
    return run_nrs


def init_writer(args: Namespace) -> tuple[SummaryWriter, str]:
    trial_path = create_savepath(args)
    writer = None
    if args.use_tb:
        writer = SummaryWriter(trial_path)
    return writer, trial_path


def make_dir(path: str):
    if not os.path.exists(path):
        try:
            os.makedirs(path)
        except:
            pass


def save_args(args: Namespace, save_path: str, writer: SummaryWriter):
    """ add hyperparameters to txt file """
    d = vars(args)
    txt = ''
    for k in d.keys():
        txt += ('{} {}\n'.format(k, d[k]))
    if writer is not None:
        writer.add_text(tag="""hypers""",
                        text_string=str(txt), global_step=None)
    with open('{}/hypers.txt'.format(save_path), 'w') as f:
        f.write(txt)
    with open('{}/hypers.pkl'.format(save_path), 'wb') as f:
        pickle.dump(d, f)


def find_best_epoch(run_path: str, scalar_name: str, best: str) -> tuple[int, float]:
    """ Find the run and epoch with the best value for a given scalar stored in the tensorboard events file
    or in a dictionary file best_epoch.pkl.
    If the dictionary file does not exist, it will be created.

    Args:
        run_path (str): Path to the run directory.
        scalar_name (str): Name of the scalar to find the best value for.
        best (str): 'min' or 'max' to indicate whether to find the minimum or maximum value."""

    # if dict exsists where the best epoch is stored, load it
    if os.path.exists(os.path.join(run_path, "best_epoch.pkl")):
        with open(os.path.join(run_path, "best_epoch.pkl"), 'rb') as f:
            # if key load_criterium exists
            dict_ = pickle.load(f)
            if scalar_name in dict_:
                epoch, val = dict_[scalar_name]
                return epoch, val
            else:
                # Extract all relevant scalar values and their epochs
                event_file_path = [f for f in os.listdir(
                    run_path) if f.startswith('events')][0]
                event_acc = EventAccumulator(event_file_path)
                event_acc.Reload()
                scalar_values = [(scalar.step, scalar.value) for scalar in event_acc.Scalars(
                    scalar_name)]
                if best == 'min':
                    epoch, val = min(scalar_values, key=lambda x: x[1])
                elif best == 'max':
                    epoch, val = max(scalar_values, key=lambda x: x[1])

            dict_[scalar_name] = (epoch, val)
            with open(os.path.join(run_path, "best_epoch.pkl"), 'wb') as f:
                pickle.dump(dict_, f)
            return epoch, val
    elif len([f for f in os.listdir(run_path) if f.startswith('events')]) > 0:
        # Extract all relevant scalar values and their epochs
        event_acc = EventAccumulator(event_file_path)
        event_acc.Reload()
        scalar_values = [(scalar.step, scalar.value) for scalar in event_acc.Scalars(
            scalar_name)]

        if best == 'min':
            epoch, val = min(scalar_values, key=lambda x: x[1])
        elif best == 'max':
            epoch, val = max(scalar_values, key=lambda x: x[1])

        with open(os.path.join(run_path, "best_epoch.pkl"), 'wb') as f:
            pickle.dump({scalar_name: (epoch, val)}, f)

        return epoch, val
    else:
        print("No events file nor best_epoch.pkl found in {}.".format(
            run_path), "Using last epoch.")
        epochs = [int(f.split("_")[-1].split(".")[0])
                  for f in os.listdir(run_path) if f.startswith("model")]
        epoch = max(epochs)
        return epoch, np.nan


def find_best_model(path: str, scalar_name: str, best: str) -> tuple[str, tuple[int, float]]:
    """ Loop over runs in a given path and find the run with the best value for a given scalar."""
    values = {}
    for run_path, _, _ in os.walk(path):
        if run_path[-4:-1] != '/00':
            continue
        epoch, val = find_best_epoch(run_path, scalar_name, best)
        values[run_path] = (epoch, val)

    if best == 'min':
        return min(values.items(), key=lambda x: x[1][1])
    elif best == 'max':
        return max(values.items(), key=lambda x: x[1][1])
