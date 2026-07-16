import os
import sys
import numpy as np
import torch as tc
import torch.nn as nn
from sklearn.mixture import GaussianMixture as GMM
from argparse import Namespace
sys.path.append("../..")
from src.rnn.models import linear_observation_model, identity_observation_model, PLRNN, clshPLRNN, shPLRNN


class RNN_cont_Model(nn.Module):

    def __init__(self, args: Namespace = None):
        super(RNN_cont_Model, self).__init__()

        if args is not None:
            self.args = args
            tc.manual_seed(args.run)

            self.control_model = nonlinear_control_model(self.args)
            self.to(args.device)

    def forward(self, X_true: tc.Tensor, S: tc.Tensor, R: tc.Tensor) -> tuple[tc.Tensor, tc.Tensor]:

        Z_enc = self.observation_model.encode(
            X_true - R @ self.observation_model.J.T)
        Z_cont = tc.zeros_like(Z_enc)
        X_cont = tc.zeros_like(X_true)
        U = tc.zeros_like(Z_enc)
        X_enc_dec = self.observation_model.decode(
            Z_enc) + R @ self.observation_model.J.T

        z_cont = Z_enc[:, 0]
        Z_cont[:, 0, :] = z_cont

        for t in range(1, X_true.shape[1]):
            z_uncont = self.latent_model(z_cont, S[:, t - 1])
            u = self.control_model(z_cont)

            z_cont = z_uncont + u

            Z_cont[:, t, :] = z_cont
            U[:, t - 1, :] = u

        U[:, -1, :] = self.control_model(z_cont)

        U_dec = self.observation_model.decode(U)

        X_cont = self.observation_model.decode(
            Z_cont) + R @ self.observation_model.J.T

        return X_cont, Z_cont, Z_enc, X_enc_dec, U_dec

    @tc.no_grad()
    def generate(self, x0: tc.Tensor, S: tc.Tensor, R: tc.Tensor, T: int) -> tuple[tc.Tensor, tc.Tensor]:

        Z = tc.zeros((T, self.args.dim_latent), device=x0.device)

        Z[0] = self.observation_model.encode(
            x0 - R[0] @ self.observation_model.J.T)
        for t in range(1, T):
            Z[t] = self.latent_model(Z[t - 1], S[t - 1]) + \
                self.control_model(Z[t - 1])
        X = self.observation_model.decode(Z) + R @ self.observation_model.J.T

        return X, Z

    @tc.no_grad()
    def init_from_path(self, path: str, epoch=None, map_location="cpu") -> int:
        args_path = "{}/hypers.pkl".format(path)
        self.args = Namespace(**np.load(args_path, allow_pickle=True))

        # backwards compatibility
        self.args.data_path = self.args.data_path.replace(
            "_sep", "").replace("home", "data")
        self.args.explained_var_path = self.args.explained_var_path.replace(
            "_sep", "").replace("home", "data")

        match self.args.observation_model:
            case 'Linear':
                self.observation_model = linear_observation_model(
                    self.args)
            case 'Identity':
                self.observation_model = identity_observation_model(
                    self.args)
                self.args.dim_latent = self.args.dim_x

        match self.args.latent_model:
            case 'PLRNN':
                self.latent_model = PLRNN(self.args)
            case 'clshPLRNN':
                self.latent_model = clshPLRNN(self.args)
            case 'shPLRNN':
                self.latent_model = shPLRNN(self.args)

        self.control_model = nonlinear_control_model(self.args)

        if isinstance(epoch, type(None)):
            # find model with highest epoch
            epochs = [int(f.split("_")[-1].split(".")[0])
                      for f in os.listdir(path) if f.startswith("model")]
            epoch = max(epochs)

        elif isinstance(epoch, int):
            pass

        print("Loading model from epoch {}".format(epoch))

        path = "{}/model_{}.pt".format(path, epoch)
        state_dict = tc.load(
            path, map_location=map_location, weights_only=True)

        # Backwards compatibility
        old_to_new_mapping = {
            "control_model.gmm_rest_weights": "control_model.gmm_0_weights",
            "control_model.gmm_rest_means": "control_model.gmm_0_means",
            "control_model.gmm_rest_covs": "control_model.gmm_0_covs",
            "control_model.gmm_ind_weights": "control_model.gmm_1_weights",
            "control_model.gmm_ind_means": "control_model.gmm_1_means",
            "control_model.gmm_ind_covs": "control_model.gmm_1_covs"
        }

        for old_key, new_key in old_to_new_mapping.items():
            if old_key in state_dict:
                state_dict[new_key] = state_dict.pop(old_key)

        self.load_state_dict(state_dict)
        return epoch

    def save_to_path(self, path: str):
        tc.save(self.state_dict(), path)


class nonlinear_control_model(nn.Module):

    def __init__(self, args: Namespace):
        super(nonlinear_control_model, self).__init__()

        self.args = args
        self.dim_latent = args.dim_latent
        self.dim_hidden = args.dim_hidden
        self.dim_input = args.dim_input

        # backwards compatibility
        if "_data.pkl" in args.data_path:
            args.data_path = args.data_path.replace(
                "_data.pkl", "_rest_ind_.pkl")

        # backwards compatibility: check if args contain the argument 'control_model'
        if not hasattr(args, 'control_model') or args.control_model == 'nonlinear':
            self.activation = nn.ReLU()
        elif args.control_model == 'linear':
            self.activation = nn.Identity()

        self.dim_cont = args.dim_cont

        self.K1 = nn.Parameter(tc.nn.init.xavier_uniform_(
            tc.empty(self.dim_cont, self.dim_latent), gain=0.1))
        self.K2 = nn.Parameter(tc.nn.init.xavier_uniform_(
            tc.empty(self.dim_latent, self.dim_cont), gain=0.1))
        self.b = nn.Parameter(tc.nn.init.normal_(
            tc.empty(self.dim_cont), mean=1, std=0.1))

        # used to compute the kernel
        mu = tc.zeros(22)
        mu[args.cont_regions] = 1
        self.mu = nn.Parameter(mu.float(), requires_grad=False)

        if args.goal != 'state':
            data = np.load(args.data_path, allow_pickle=True)

            gmm_0 = GMM(n_components=6, random_state=1)
            gmm_0.fit(data[0])

            gmm_1 = GMM(n_components=6, random_state=1)
            gmm_1.fit(data[1])

            # safe gmm parameters as model parameters
            self.gmm_0_weights = nn.Parameter(tc.tensor(
                gmm_0.weights_, dtype=tc.float32), requires_grad=False)
            self.gmm_0_means = nn.Parameter(tc.tensor(
                gmm_0.means_, dtype=tc.float32), requires_grad=False)
            self.gmm_0_covs = nn.Parameter(tc.tensor(gmm_0.covariances_,
                                                     dtype=tc.float32), requires_grad=False)

            self.gmm_1_weights = nn.Parameter(tc.tensor(
                gmm_1.weights_, dtype=tc.float32), requires_grad=False)
            self.gmm_1_means = nn.Parameter(tc.tensor(
                gmm_1.means_, dtype=tc.float32), requires_grad=False)
            self.gmm_1_covs = nn.Parameter(tc.tensor(gmm_1.covariances_,
                                                     dtype=tc.float32), requires_grad=False)

    def forward(self, z: tc.Tensor) -> tc.Tensor:
        return (self.activation(z @ self.K1.T + self.b) @ self.K2.T) @ self.kernel @ self.kernel.T

    def update_kernel(self, decoder: tc.Tensor) -> None:
        # computes the kernel (null space) space spanned by the rows of the decoder where mu is zero
        V = tc.linalg.svd(
            decoder.weight[self.mu.repeat_interleave(3) == 0])[2]
        self.kernel = V.T[:, 3 * (self.mu == 0).sum():]
