import numpy as np
import torch as tc
import torch.nn as nn
from argparse import Namespace
import os


class RNN_Model(nn.Module):

    def __init__(self, args: Namespace = None):
        super(RNN_Model, self).__init__()

        if args is not None:
            self.args = args
            tc.manual_seed(args.run)

            match args.observation_model:
                case 'Linear':
                    self.observation_model = linear_observation_model(
                        self.args)
                case 'Identity':
                    self.observation_model = identity_observation_model(
                        self.args)
                    self.args.dim_latent = self.args.dim_x

            match args.latent_model:
                case 'PLRNN':
                    self.latent_model = PLRNN(self.args)
                case 'clshPLRNN':
                    self.latent_model = clshPLRNN(self.args)
                case 'shPLRNN':
                    self.latent_model = shPLRNN(self.args)

            self.to(args.device)

    def forward(self, X_true: tc.Tensor, S: tc.Tensor, R: tc.Tensor, alpha: float) -> tuple[tc.Tensor, tc.Tensor]:

        Z_enc = self.observation_model.encode(
            X_true - R @ self.observation_model.J.T)
        Z_pred = tc.zeros_like(Z_enc)
        X_pred = tc.zeros_like(X_true)
        X_enc_dec = self.observation_model.decode(
            Z_enc) + R @ self.observation_model.J.T

        z_pred = Z_enc[:, 0]
        Z_pred[:, 0, :] = z_pred

        for t in range(1, X_true.shape[1]):
            z_tf = self.teacher_forcing(z_pred, Z_enc[:, t - 1], alpha)
            z_pred = self.latent_model(z_tf, S[:, t - 1])

            Z_pred[:, t, :] = z_pred

        X_pred = self.observation_model.decode(
            Z_pred) + R @ self.observation_model.J.T

        return X_pred, Z_pred, Z_enc, X_enc_dec

    def teacher_forcing(self, z_hat: tc.Tensor, z: tc.Tensor, alpha) -> tc.Tensor:
        return (1 - alpha) * z_hat + alpha * z

    @tc.no_grad()
    def generate(self, x0: tc.Tensor, S: tc.Tensor, R: tc.Tensor, T: int) -> tuple[tc.Tensor, tc.Tensor]:

        Z = tc.zeros((T, self.args.dim_latent), device=x0.device)

        Z[0] = self.observation_model.encode(
            x0 - R[0] @ self.observation_model.J.T)
        for t in range(1, T):
            Z[t] = self.latent_model(Z[t - 1], S[t - 1])
        X = self.observation_model.decode(Z) + R @ self.observation_model.J.T

        return X, Z

    @tc.no_grad()
    def comp_lyapunov_spectrum(self, Z: tc.Tensor) -> tc.Tensor:
        jacobians = tc.diag(self.latent_model.A) + \
            self.latent_model.comp_cross_connection_w(Z)
        # apply qr decomposition method
        Q = tc.eye(jacobians.shape[1], device=Z.device)
        spectrum = tc.zeros(Z.shape[1], device=Z.device)
        for i in range(jacobians.shape[0]):
            Q = jacobians[i] @ Q
            Q, R = tc.linalg.qr(Q)
            spectrum += tc.log(tc.abs(tc.diag(R)))
        return spectrum / jacobians.shape[0]

    @tc.no_grad()
    def init_from_path(self, path: str, epoch=None, map_location="cpu") -> int:
        args_path = "{}/hypers.pkl".format(path)
        self.args = Namespace(**np.load(args_path, allow_pickle=True))

        match self.args.observation_model:
            case 'Linear':
                self.observation_model = linear_observation_model(self.args)
            case 'Identity':
                self.observation_model = identity_observation_model(self.args)
                self.args.dim_latent = self.args.dim_x

        match self.args.latent_model:
            case 'PLRNN':
                self.latent_model = PLRNN(self.args)
            case 'clshPLRNN':
                self.latent_model = clshPLRNN(self.args)
            case 'shPLRNN':
                self.latent_model = shPLRNN(self.args)

        if isinstance(epoch, type(None)):
            # find model with highest epoch
            epochs = [int(f.split("_")[-1].split(".")[0])
                      for f in os.listdir(path) if f.startswith("model")]
            epoch = max(epochs)

        elif isinstance(epoch, int):
            pass

        path = "{}/model_{}.pt".format(path, epoch)
        state_dict = tc.load(
            path, map_location=map_location, weights_only=True)
        # temporary fix: rename the key "observation_model.J.weight" to "observation_model.J" and remove the key "observation_model.encoder.weight"
        if "observation_model.J.weight" in state_dict:
            state_dict["observation_model.J"] = state_dict.pop(
                "observation_model.J.weight")
            state_dict.pop("observation_model.encoder.weight")
        self.load_state_dict(state_dict)
        return epoch

    def save_to_path(self, path: str):
        tc.save(self.state_dict(), path)


class latent_model(nn.Module):

    def __init__(self, args: Namespace):
        super(latent_model, self).__init__()

        self.args = args
        self.dim_latent = args.dim_latent
        self.dim_hidden = args.dim_hidden
        self.dim_input = args.dim_input

        self.activation = nn.ReLU()


class PLRNN(latent_model):

    def __init__(self, args: Namespace):
        super(PLRNN, self).__init__(args)

        self.A = nn.Parameter(nn.init.uniform_(
            tc.empty(self.dim_latent), a=0, b=1))
        self.W = nn.Parameter(nn.init.xavier_uniform_(
            tc.empty(self.dim_latent, self.dim_latent), gain=0.1))
        self.C = nn.Parameter(nn.init.xavier_uniform_(
            tc.empty(self.dim_latent, self.dim_input), gain=0.1))
        self.h = nn.Parameter(nn.init.uniform_(
            tc.empty(self.dim_latent), a=-1, b=1))
        self.mean_center_mtx = nn.Parameter((tc.diag(tc.ones(
            self.dim_latent)) - tc.ones(self.dim_latent, self.dim_latent)) / self.dim_latent, requires_grad=False)

    def forward(self, z: tc.Tensor, s: tc.Tensor) -> tc.Tensor:
        return self.A * z + self.activation(z @ self.mean_center_mtx) @ (self.W.T - tc.diag(tc.diag(self.W.T))) + self.h + s @ self.C.T

    def regularization_loss(self) -> tc.Tensor:
        regularization_loss = (self.args.lambda_reg[0] * nn.functional.mse_loss(self.A, 0.9 * tc.ones_like(self.A))
                               + self.args.lambda_reg[1] * nn.functional.mse_loss(self.W, tc.zeros_like(self.W))
                               + self.args.lambda_reg[2] * nn.functional.mse_loss(self.h, tc.zeros_like(self.h))
                               + self.args.lambda_reg[3] * nn.functional.mse_loss(self.C, tc.zeros_like(self.C)))
        return regularization_loss


class shPLRNN(latent_model):

    def __init__(self, args: Namespace):
        super(shPLRNN, self).__init__(args)

        self.A = nn.Parameter(tc.nn.init.uniform_(
            tc.empty(self.dim_latent), a=0, b=1))
        self.W1 = nn.Parameter(tc.nn.init.xavier_uniform_(
            tc.empty(self.dim_latent, self.dim_hidden), gain=0.1))
        self.W2 = nn.Parameter(tc.nn.init.xavier_uniform_(
            tc.empty(self.dim_hidden, self.dim_latent), gain=0.1))
        self.C = nn.Parameter(tc.nn.init.xavier_uniform_(
            tc.empty(self.dim_latent, self.dim_input), gain=0.1))
        self.h1 = nn.Parameter(tc.nn.init.uniform_(
            tc.empty(self.dim_latent), a=-1, b=1))
        self.h2 = nn.Parameter(tc.nn.init.uniform_(
            tc.empty(self.dim_hidden), a=-1, b=1))

    def forward(self, z: tc.Tensor, s: tc.Tensor) -> tc.Tensor:
        return self.A * z + self.activation(z @ self.W2.T + self.h2)  @ self.W1.T + self.h1 + s @ self.C.T

    def regularization_loss(self) -> tc.Tensor:
        regularization_loss = (self.args.lambda_reg[0] * nn.functional.mse_loss(self.A, 0.9 * tc.ones_like(self.A))
                               + self.args.lambda_reg[1] * nn.functional.mse_loss(self.W1, tc.zeros_like(self.W1))
                               + self.args.lambda_reg[2] * nn.functional.mse_loss(self.W2, tc.zeros_like(self.W2))
                               + self.args.lambda_reg[3] * nn.functional.mse_loss(self.h1, tc.zeros_like(self.h1))
                               + self.args.lambda_reg[4] * nn.functional.mse_loss(self.h2, tc.zeros_like(self.h2))
                               + self.args.lambda_reg[5] * nn.functional.mse_loss(self.C, tc.zeros_like(self.C)))
        return regularization_loss

    def comp_cross_connection_w(self, Z: tc.Tensor) -> tc.Tensor:
        D1 = (tc.einsum("ij,kj->ki", self.W2, Z) +
              self.h2).heaviside(tc.tensor([0], dtype=tc.float, device=Z.device))
        return tc.einsum("ij,lj,jk->lik", self.W1, D1, self.W2)


class clshPLRNN(latent_model):

    def __init__(self, args: Namespace):
        super(clshPLRNN, self).__init__(args)

        self.A = nn.Parameter(tc.nn.init.uniform_(
            tc.empty(self.dim_latent), a=0, b=1))
        self.W1 = nn.Parameter(tc.nn.init.xavier_uniform_(
            tc.empty(self.dim_latent, self.dim_hidden), gain=1.0))
        self.W2 = nn.Parameter(tc.nn.init.xavier_uniform_(
            tc.empty(self.dim_hidden, self.dim_latent), gain=1.0))
        self.C = nn.Parameter(tc.nn.init.xavier_uniform_(
            tc.empty(self.dim_latent, self.dim_input), gain=1.0))
        self.h1 = nn.Parameter(tc.nn.init.normal_(
            tc.empty(self.dim_latent), mean=0, std=1))
        self.h2 = nn.Parameter(tc.nn.init.normal_(
            tc.empty(self.dim_hidden), mean=0, std=1))

    def forward(self, z: tc.Tensor, s: tc.Tensor) -> tc.Tensor:
        return self.A * z + (self.activation(z @ self.W2.T + self.h2) - self.activation(z @ self.W2.T))  @ self.W1.T + self.h1 + s @ self.C.T

    def regularization_loss(self) -> tc.Tensor:
        regularization_loss = (self.args.lambda_reg[0] * nn.functional.mse_loss(self.A, 0.9 * tc.ones_like(self.A))
                               + self.args.lambda_reg[1] * nn.functional.mse_loss(self.W1, tc.zeros_like(self.W1))
                               + self.args.lambda_reg[2] * nn.functional.mse_loss(self.W2, tc.zeros_like(self.W2))
                               + self.args.lambda_reg[3] * nn.functional.mse_loss(self.h1, tc.zeros_like(self.h1))
                               + self.args.lambda_reg[4] * nn.functional.mse_loss(self.h2, tc.zeros_like(self.h2))
                               + self.args.lambda_reg[5] * nn.functional.mse_loss(self.C, tc.zeros_like(self.C)))
        return regularization_loss

    def comp_cross_connection_w(self, Z: tc.Tensor) -> tc.Tensor:
        D1 = (tc.einsum("ij,kj->ki", self.W2, Z) +
              self.h2).heaviside(tc.tensor([0], dtype=tc.float, device=Z.device))
        D2 = tc.einsum("ij,kj->ki", self.W2,
                       Z).heaviside(tc.tensor([0], dtype=tc.float, device=Z.device))
        return tc.einsum("ij,lj,jk->lik", self.W1, (D1 - D2), self.W2)


class observation_model(nn.Module):

    def __init__(self, args: Namespace):
        super(observation_model, self).__init__()

        self.args = args
        self.dim_latent = args.dim_latent
        self.dim_obs = args.dim_x
        self.dim_artifact = args.dim_artifact

        self.J = nn.Parameter(nn.init.xavier_uniform_(
            tc.empty(self.dim_obs, self.dim_artifact), gain=0.1))


class linear_observation_model(observation_model):

    def __init__(self, args: Namespace):
        super(linear_observation_model, self).__init__(args)

        self.decoder = nn.Linear(self.dim_latent, self.dim_obs, bias=False)
        tc.nn.init.xavier_uniform_(self.decoder.weight, gain=1)

    def encode(self, X: tc.Tensor) -> tc.Tensor:
        # pseudo-inverse
        encoder_weight = tc.pinverse(self.decoder.weight)
        return X @ encoder_weight.T

    def decode(self, Z: tc.Tensor) -> tc.Tensor:
        return self.decoder(Z)

    def condition_number_loss(self) -> tc.Tensor:
        return (1 - tc.linalg.cond(self.decoder.weight))**2


class identity_observation_model(observation_model):

    def __init__(self, args: Namespace):
        super(identity_observation_model, self).__init__(args)

    def encode(self, X: tc.Tensor) -> tc.Tensor:
        return X

    def decode(self, Z: tc.Tensor) -> tc.Tensor:
        return Z
