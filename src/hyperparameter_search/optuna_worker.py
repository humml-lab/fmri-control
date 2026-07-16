import os
import sys
import optuna
from src.rnn.main import main_rnn
import argparse
import copy
sys.path.append(os.path.abspath(
    os.path.join(os.path.dirname(__file__), '../../')))
from src.hyperparameter_search.search_space.search_space import SearchSpace
from src.hyperparameter_search.search_space.optuna_search_space import OptunaSearchSpace


def find_search_spaces(args, path=None):
    """Recursively finds all SearchSpace instances and their paths."""
    if path is None:
        path = []

    spaces = []
    if isinstance(args, dict):
        for key, value in args.items():
            spaces.extend(find_search_spaces(value, path + [key]))
    elif isinstance(args, list):
        for i, item in enumerate(args):
            spaces.extend(find_search_spaces(item, path + [i]))
    elif isinstance(args, (SearchSpace, OptunaSearchSpace)):
        spaces.append((path, args))

    return spaces


def optuna_suggest_task(args: argparse.Namespace, trial: optuna.trial.Trial) -> argparse.Namespace:
    """
    Generates a named configuration for a single Optuna trial based on the base config.
    """
    search_spaces_with_paths = find_search_spaces(vars(args))

    if not search_spaces_with_paths:
        return "base", args

    paths, search_space_objects = zip(*search_spaces_with_paths)
    search_space_objects: list[OptunaSearchSpace]

    suggested_args = copy.deepcopy(args)
    name_parts = []

    for path_list, space_obj in zip(paths, search_space_objects):
        if space_obj.type == "int":
            value = trial.suggest_int(space_obj.label, space_obj.args["min"], space_obj.args["max"], step=space_obj.args.get(
                "step", 1), log=space_obj.args.get("log", False))
        elif space_obj.type == "float":
            value = trial.suggest_float(space_obj.label, space_obj.args["min"], space_obj.args["max"], step=space_obj.args.get(
                "step", 1), log=space_obj.args.get("log", False))
        elif space_obj.type == "categorical":
            value = trial.suggest_categorical(
                space_obj.label, space_obj.args["choices"])
        else:
            raise ValueError(
                f"Unsupported Optuna search space type: {space_obj.type}")
        
        set_value_at_path(suggested_args, path_list, value)

        if space_obj.label:
            formatted_value = space_obj.value_formatter(value)
            name_parts.append(f"{space_obj.label}={formatted_value}")

        trial_name = ("_".join(name_parts) or "base")
    suggested_args.name += f"/{trial_name}"

    return suggested_args


class RNN_Training_Objective():
    def __init__(self, args: argparse.Namespace):
        self.args = args

    def __call__(self,
                 trial: optuna.trial.Trial) -> float:

        suggested_args = optuna_suggest_task(self.args, trial)
        suggested_args.optuna_trial = trial.number
        print(f"Starting trial {trial.number}.")
        best_test_loss = main_rnn(suggested_args, optuna_trial=trial)

        return best_test_loss


def run_optuna_subprocess(args: argparse.Namespace,
                          study_name: str,
                          n_trials: int):
    study = optuna.load_study(study_name=study_name,
                              storage=f"sqlite:///{os.path.join(args.base_path, args.experiment, args.name, study_name)}")

    objective = RNN_Training_Objective(args)
    study.optimize(objective, n_trials=n_trials)

def set_value_at_path(config, path: list, value):
    """Sets a value in a nested Namespace/dict/list at a given path."""
    obj = config
    for key in path[:-1]:
        if isinstance(obj, argparse.Namespace):
            # If attribute doesn't exist, create Namespace
            if getattr(obj, key, None) is None:
                setattr(obj, key, argparse.Namespace())
            obj = getattr(obj, key)

        elif isinstance(obj, dict):
            if obj.get(key) is None:
                obj[key] = {}
            obj = obj[key]

        elif isinstance(obj, list):
            key = int(key)  # ensure index
            while len(obj) <= key:
                obj.append(argparse.Namespace()) 
            obj = obj[key]

        else:
            raise TypeError(f"Unsupported container type: {type(obj)}")

    # Now set final value
    last_key = path[-1]
    if isinstance(obj, argparse.Namespace):
        setattr(obj, last_key, value)
    elif isinstance(obj, dict):
        obj[last_key] = value
    elif isinstance(obj, list):
        last_key = int(last_key)
        while len(obj) <= last_key:
            obj.append(None)
        obj[last_key] = value
    else:
        raise TypeError(f"Unsupported container type at end: {type(obj)}")
