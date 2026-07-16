import sys
import argparse
import torch as tc
tc.set_num_threads(1)
from bptt import *
from models import RNN_Model
sys.path.append(os.path.abspath(
    os.path.join(os.path.dirname(__file__), '../../')))
from src.rnn.dataset import load_data
from src.utils import get_device


def get_args():
    parser = argparse.ArgumentParser(description="RNN Training")

    parser.add_argument('--base_path', type=str, default='base_path')
    parser.add_argument('--experiment', type=str, default='experiment_1')
    parser.add_argument('--name', type=str, default='name_1')
    parser.add_argument('--run', type=int, default=None)

    # -1 = CPU, 0 = GPU 0, etc.
    parser.add_argument('--gpu_id', type=int, default=None)
    # tensorboard
    parser.add_argument('--use_tb', type=int, default=1)

    # dataset
    parser.add_argument('--data_path', type=str,
                        default='data_path_1')
    parser.add_argument('--inputs_path', type=str, default=None)
    parser.add_argument('--artifacts_path', type=str, default=None)
    parser.add_argument('--train_test_split', type=float, default=0.8)

    # model
    parser.add_argument('--latent_model', type=str,
                        choices=["clshPLRNN", "clshPLRNN", "PLRNN"], default='clshPLRNN')
    parser.add_argument('--dim_latent', type=int, default=10)
    parser.add_argument('--dim_hidden', type=int, default=20)

    # obs_model
    parser.add_argument('--observation_model', type=str,
                        choices=["Linear", "Identity"], default="Identity")

    # loss weights
    parser.add_argument('--lambda_obs_model', type=float, default=0)
    # shPLRNN:[A, W1, W2, h1, h2, C], PLRNN:[A, W, h, C]
    parser.add_argument('--lambda_reg', type=list, default=[0, 0, 0, 0, 0, 0])
    parser.add_argument('--lambda_z', type=float, default=0)

    # teacher forcing
    parser.add_argument('--alpha_start', '-tfa', type=float, default=0.5)
    parser.add_argument('--alpha_end', '-tfa2', type=float, default=0.01)

    # BPTT
    parser.add_argument('--optimizer', type=str, default='RAdam')
    parser.add_argument('--batch_size', '-bs', type=int, default=2)
    parser.add_argument('--batches_per_epoch', '-bpe', type=int, default=1)
    parser.add_argument('--seq_len', '-sl', type=int, default=32)
    parser.add_argument('--save_step', '-ss', type=int, default=500)
    parser.add_argument('--learning_rate', '-lr', type=float, default=1e-4)
    parser.add_argument('--lr_decay', '-lrd', type=float, default=1)
    parser.add_argument('--epochs', '-n', type=int, default=50000)
    parser.add_argument('--gradient_clipping', '-gc', type=float, default=10.)

    return parser.parse_args()


def main_rnn(args, optuna_trial=None):

    args.device = get_device(args.gpu_id)

    args, train_set, test_set = load_data(args)

    model = RNN_Model(args)

    training_algorithm = BPTT_DEP(
        args, model, train_set, test_set, optuna_trial=optuna_trial)

    best_loss_test = training_algorithm.train()

    return best_loss_test


if __name__ == '__main__':
    args = get_args()
    main_rnn(args)
