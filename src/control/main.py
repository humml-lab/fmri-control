import os
import sys
import argparse
import torch as tc
tc.set_num_threads(1)
from bptt import BPTT_cont
from models import RNN_cont_Model
from rnn.models import RNN_Model
import rnn.dataset as dataset
import numpy as np
import re
sys.path.append("..")
from utils import *


def get_args():
    parser = argparse.ArgumentParser(description="RNN Training")

    parser.add_argument('--base_path', type=str,
                        default='results')
    parser.add_argument('--experiment', type=str, default='test')
    parser.add_argument('--name', type=str, default='test1')
    parser.add_argument('--run', type=int, default=1)

    # -1 = CPU, 0 = GPU 0, etc.
    parser.add_argument('--gpu_id', type=int, default=2)
    # tensorboard
    parser.add_argument('--use_tb', type=int, default=1)
    parser.add_argument('--compile', type=int, default=0)

    # dataset
    parser.add_argument('--train_test_split', type=float, default=0.75)

    # model
    parser.add_argument('--model_path', type=str, default=None)
    parser.add_argument('--load_criterium', type=str, default=None)
    parser.add_argument('--goal', default='state', choices=[
                        'state', 0, 1])
    parser.add_argument('--load_max_min', type=str, default='min')
    parser.add_argument('--dim_cont', type=int, default=10)
    parser.add_argument('--cont_regions', type=list, default=[])
    parser.add_argument('--control_model', type=str, default='nonlinear',
                        choices=['nonlinear', 'linear'])

    # loss weights
    parser.add_argument('--lambda_reg_l2', type=int, default=0.0)

    # BPTT
    parser.add_argument('--optimizer', type=str, default='RAdam')
    parser.add_argument('--batch_size', '-bs', type=int, default=2)
    parser.add_argument('--seq_len', '-sl', type=int, default=10)
    parser.add_argument('--save_step', '-ss', type=int, default=100)
    parser.add_argument('--learning_rate', '-lr', type=float, default=1e-4)
    parser.add_argument('--lr_decay', '-lrd', type=float, default=1)
    parser.add_argument('--epochs', '-n', type=int, default=20000)
    parser.add_argument('--gradient_clipping', '-gc', type=float, default=10.)

    return parser.parse_args()


def main_control(args):

    args.device = get_device(args.gpu_id)

    #  find best epoch to load the RNN model
    args.model_path, (epoch, _) = find_best_model(
        args.model_path, args.load_criterium, args.load_max_min)

    rnn_model = RNN_Model()
    rnn_model.init_from_path(args.model_path, epoch=epoch)

    # merge old args and new args and, if there are any conflicts, use the new args
    for key, val in vars(rnn_model.args).items():
        if key not in vars(args):
            setattr(args, key, val)

    # prepare data. depending on the goal (state or set), the goal state is used or not
    subject = re.search(r'([0-9]{4})', args.model_path).group(1)
    data_root = os.environ.get(
        "FMRI_CONTROL_DATA_ROOT",
        os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "fmri_data")),
    )
    args.data_path = os.path.join(data_root, "data", f"{subject}_dis_rest2.pkl")
    args.explained_var_path = os.path.join(
        data_root, "explained_var", f"{subject}_explained_var.pkl"
    )
    data_concat = np.concatenate(np.load(args.data_path, allow_pickle=True))
    target_state = np.load(os.path.join(data_root, "data", f"{subject}_goal_state.npy"))
    control_data = [tc.concatenate([tc.Tensor(data_concat[i]).reshape(1, -1), tc.zeros(args.seq_len - 11, 66), tc.Tensor(target_state).repeat(10).reshape(10, -1)], dim=0)
                    for i in range(len(data_concat))]

    # shuffle the data list
    np.random.seed(0)
    permutation = np.random.permutation(320)
    control_data = [control_data[i] for i in permutation]

    train_control_data = control_data[:int(
        args.train_test_split * len(control_data))]
    test_control_data = control_data[int(
        args.train_test_split * len(control_data)):]

    train_set = dataset.RNN_Dataset_trial(args, train_control_data)
    test_set = dataset.RNN_Dataset_trial(args, test_control_data)

    if isinstance(args.dim_cont, float):
        args.dim_cont = int(args.dim_x * args.dim_cont)

    # initialize the control model and reuse the learned parameters from the RNN model
    cont_model = RNN_cont_Model(args)
    cont_model.latent_model = rnn_model.latent_model.to(args.device)
    cont_model.observation_model = rnn_model.observation_model.to(args.device)

    # freeze all parameters from latent model and observation model
    for param in cont_model.latent_model.parameters():
        param.requires_grad = False
    for param in cont_model.observation_model.parameters():
        param.requires_grad = False

    if args.compile:
        # compile forward pass
        cont_model = tc.compile(cont_model, backend="aot_eager")

    training_algorithm = BPTT_cont(
        args, cont_model, train_set, test_set)
    training_algorithm.train()


if __name__ == '__main__':
    args = get_args()
    main_control(args)
