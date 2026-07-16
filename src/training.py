import os
import sys
from torch.utils.data import Dataset, DataLoader
from argparse import Namespace
from torch.optim.lr_scheduler import ExponentialLR
import torch.nn as nn
import torch as tc
import optuna
sys.path.append(os.path.abspath(
    os.path.join(os.path.dirname(__file__), '../')))
from src.utils import *


class Training_Base_Class():

    """ Base class for training algorithms
    child class should implement the train methods
    """

    def __init__(self, args: Namespace, model: nn.Module, train_set: Dataset, test_set: Dataset, optuna_trial=None):

        self.args = args
        self.model = model

        self.train_set = train_set
        self.test_set = test_set

        self.train_data_loader = DataLoader(
            train_set, batch_size=args.batch_size, shuffle=True, pin_memory=True)
        self.test_data_loader = DataLoader(
            test_set, batch_size=512, shuffle=False, pin_memory=True)

        self.optuna_trial = optuna_trial

        self.writer, self.save_path = init_writer(args)
        save_args(args, self.save_path, self.writer)

        match args.optimizer:
            case 'Adam':
                self.optimizer = tc.optim.Adam(
                    model.parameters(), lr=args.learning_rate)
            case 'SGD':
                self.optimizer = tc.optim.SGD(
                    model.parameters(), lr=args.learning_rate)
            case 'RAdam':
                self.optimizer = tc.optim.RAdam(
                    model.parameters(), lr=args.learning_rate)
            case 'RMSprop':
                self.optimizer = tc.optim.RMSprop(
                    model.parameters(), lr=args.learning_rate)

        # initialize the learning rate scheduler
        lr_decay_rate = tc.exp(
            tc.log(tc.Tensor((self.args.lr_decay, ))) / self.args.epochs).item()
        self.scheduler = ExponentialLR(self.optimizer, lr_decay_rate)

    def loss(self, X_true: tc.Tensor, X_pred: tc.Tensor, Z_enc: tc.Tensor, Z_pred: tc.Tensor, X_enc_dec: tc.Tensor,
             weights: tc.Tensor = None) -> tuple[tc.Tensor, tc.Tensor, tc.Tensor, tc.Tensor]:

        if weights is not None:
            X_pred = X_pred * weights
            X_true = X_true * weights
            Z_enc = Z_enc * weights
            Z_pred = Z_pred * weights
            X_enc_dec = X_enc_dec * weights

        loss_x = tc.nn.functional.mse_loss(X_pred, X_true)
        loss_z = tc.nn.functional.mse_loss(Z_enc, Z_pred)
        loss_obs = tc.nn.functional.mse_loss(X_true, X_enc_dec)

        # if linear observation model, ensure matrix is invertible
        if self.args.observation_model == "Linear":
            loss_obs = self.model.observation_model.condition_number_loss()

        return loss_x, loss_z, loss_obs

    @tc.no_grad()
    def evaluate_loss(self, test=False) -> tuple[tc.Tensor, tc.Tensor, tc.Tensor]:
        data_loader = self.test_data_loader if test else self.train_data_loader

        n_batch = 0
        loss_x, loss_z, loss_obs = 0, 0, 0
        while n_batch < min(self.args.batches_per_epoch, len(data_loader)):
            X_true, S, R = next(iter(data_loader))
            X_true, S, R = X_true.to(self.args.device), S.to(
                self.args.device), R.to(self.args.device)
            X_pred, Z_pred, Z_enc, X_enc_dec = self.model(
                X_true, S, R, alpha=0)
            loss_x_, loss_z_, loss_obs_ = self.loss(
                X_true, X_pred, Z_enc, Z_pred, X_enc_dec)
            loss_x += loss_x_
            loss_z += loss_z_
            loss_obs += loss_obs_
            n_batch += 1
        return loss_x / n_batch, loss_z / n_batch, loss_obs / n_batch

    @tc.no_grad()
    def gradient_norm(self) -> tc.Tensor:
        return tc.norm(tc.stack([tc.norm(p.grad) for p in self.model.parameters() if p.grad is not None]))

    @tc.no_grad()
    def logging_step(self, epoch: int, losses: dict, metrics: dict, figures: dict):
        """ Log the losses, metrics and figures to tensorboard """

        for loss in losses:
            self.writer.add_scalar(loss, losses[loss], epoch)

        for metric in metrics:
            self.writer.add_scalar(metric, metrics[metric], epoch)

        for figure in figures:
            self.writer.add_figure(figure, figures[figure], epoch)

        gradient_norm = self.gradient_norm().half()
        self.writer.add_scalar('Gradient norm', gradient_norm, epoch)

    @tc.no_grad()
    def optuna_report(self,
                      value: dict,
                      epoch: int,
                      ) -> None:
        """ Report the current value to optuna and check if the trial should be pruned."""

        self.optuna_trial.report(
            value,
            step=epoch,
        )

        if self.optuna_trial.should_prune():
            raise optuna.TrialPruned(
                f"Trial was pruned at epoch {epoch} with reported value {value}."
            )
