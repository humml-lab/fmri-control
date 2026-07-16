import os
import numpy as np
import torch as tc
from torch.utils.data import Dataset
import os
from analyses.analysis_utils import data_path


def load_data(args, test_trials=False):
    assert os.path.exists(os.path.join(data_path, args.data_path))

    data = np.load(os.path.join(data_path, args.data_path),
                   allow_pickle=True)

    # trial structured data
    if isinstance(data, list):
        data = [tc.as_tensor(data[i]).float() for i in range(len(data))]

        # if no inputs and are provided, assume zero inputs
        if args.inputs_path is not None:
            assert os.path.exists(args.inputs_path)
            inputs = np.load(os.path.join(
                data_path, args.inputs_path), allow_pickle=True)
            inputs = [tc.Tensor(inputs[i]).float() for i in range(len(inputs))]
            assert data[0].shape[0] == inputs[0].shape[0] and len(
                data) == len(inputs)
        else:
            inputs = [tc.zeros(data[i].shape[0], 1) for i in range(len(data))]

        # if no artifacts are provided, assume zero artifacts
        if args.artifacts_path is not None:
            assert os.path.exists(args.artifacts_path)
            artifacts = np.load(os.path.join(
                data_path, args.artifacts_path), allow_pickle=True)
            artifacts = [tc.Tensor(artifacts[i]).float()
                         for i in range(len(artifacts))]
            assert data[0].shape[0] == artifacts[0].shape[0] and len(
                data) == len(artifacts)
        else:
            artifacts = [tc.zeros(data[i].shape[0], 1)
                         for i in range(len(data))]

        # train-test split
        if test_trials:
            train_data = data[:int(args.train_test_split * len(data))]
            test_data = data[int(args.train_test_split * len(data)):]
            train_inputs = inputs[:int(args.train_test_split * len(data))]
            test_inputs = inputs[int(args.train_test_split * len(data)):]
            train_artifacts = artifacts[:int(
                args.train_test_split * len(data))]
            test_artifacts = artifacts[int(args.train_test_split * len(data)):]
        else:
            train_data = [
                data[i][:int(args.train_test_split * len(data[i]))] for i in range(len(data))]
            test_data = [
                data[i][int(args.train_test_split * len(data[i])):] for i in range(len(data))]
            train_inputs = [inputs[i][:int(
                args.train_test_split * len(inputs[i]))] for i in range(len(inputs))]
            test_inputs = [inputs[i][int(
                args.train_test_split * len(inputs[i])):] for i in range(len(inputs))]
            train_artifacts = [artifacts[i][:int(
                args.train_test_split * len(artifacts[i]))] for i in range(len(artifacts))]
            test_artifacts = [artifacts[i][int(
                args.train_test_split * len(artifacts[i])):] for i in range(len(artifacts))]

    else:
        data = tc.Tensor(np.load(os.path.join(
            data_path, args.data_path), allow_pickle=True)).float()

        # if no inputs are provided, assume zero inputs
        if args.inputs_path is not None:
            assert os.path.exists(args.inputs_path)
            inputs = tc.Tensor(
                np.load(os.path.join(data_path, args.inputs_path), allow_pickle=True)).float()
            assert data.shape[0] == inputs.shape[0]
        else:
            inputs = tc.zeros(data.shape[0], 1)

        # if no artifacts are provided, assume zero artifacts
        if args.artifacts_path is not None:
            assert os.path.exists(args.artifacts_path)
            artifacts = tc.Tensor(
                np.load(os.path.join(data_path, args.artifacts_path), allow_pickle=True)).float()
            assert data.shape[0] == artifacts.shape[0]
        else:
            artifacts = tc.zeros(data.shape[0], 1)

        # train-test split
        train_data = data[:int(args.train_test_split * len(data))]
        test_data = data[int(args.train_test_split * len(data)):]
        train_inputs = inputs[:int(args.train_test_split * len(data))]
        test_inputs = inputs[int(args.train_test_split * len(data)):]
        train_artifacts = artifacts[:int(args.train_test_split * len(data))]
        test_artifacts = artifacts[int(args.train_test_split * len(data)):]

    args.dim_x = data[0].shape[-1]
    args.dim_input = inputs[0].shape[-1]
    args.dim_artifact = artifacts[0].shape[-1]
    if isinstance(args.dim_latent, float):
        args.dim_latent = int(args.dim_x * args.dim_latent)

    match isinstance(data, list):
        case True:
            train_set = RNN_Dataset_trial(
                args, train_data, train_inputs, train_artifacts)
            test_set = RNN_Dataset_trial(
                args, test_data, test_inputs, test_artifacts)
        case False:
            train_set = RNN_Dataset(
                args, train_data, train_inputs, train_artifacts)
            test_set = RNN_Dataset(
                args, test_data, test_inputs, test_artifacts)

    return args, train_set, test_set


class RNN_Dataset(Dataset):

    def __init__(self, args, data, inputs=None, artifacts=None):

        self.args = args
        self.data = data
        self.inputs = inputs if inputs is not None else tc.zeros(
            data.shape[0], 1)
        self.artifacts = artifacts if artifacts is not None else tc.zeros(
            data.shape[0], 1)

    def __len__(self):
        return len(self.data) - self.args.seq_len + 1

    def __getitem__(self, idx):
        return self.data[idx:idx + self.args.seq_len], self.inputs[idx:idx + self.args.seq_len], self.artifacts[idx:idx + self.args.seq_len]

    def get_slice(self, T):
        yield self.data[:T], self.inputs[:T], self.artifacts[:T]


class RNN_Dataset_trial(Dataset):

    def __init__(self, args, data, inputs=None, artifacts=None):

        self.args = args
        self.data = data
        self.inputs = inputs if inputs is not None else [
            tc.zeros(data[i].shape[0], 1) for i in range(len(data))]
        self.artifacts = artifacts if artifacts is not None else [
            tc.zeros(data[i].shape[0], 1) for i in range(len(data))]
        self.cum_trial_lengths = np.concatenate(
            ([0], np.cumsum([len(trial) - self.args.seq_len + 1 for trial in self.data])))

    def __len__(self):
        return self.cum_trial_lengths[-1]

    def __getitem__(self, idx):
        trial_idx = np.searchsorted(
            self.cum_trial_lengths, idx, side='right') - 1
        idx = idx - self.cum_trial_lengths[trial_idx]
        return self.data[trial_idx][idx:idx + self.args.seq_len], self.inputs[trial_idx][idx:idx + self.args.seq_len], self.artifacts[trial_idx][idx:idx + self.args.seq_len]

    def get_slice(self, T):
        for trial_idx in range(len(self.data)):
            yield self.data[trial_idx][:T], self.inputs[trial_idx][:T], self.artifacts[trial_idx][:T]
