import sys
import os
from torch.utils.data import Dataset
from argparse import Namespace
import time
import torch.nn as nn
import torch as tc
import numpy as np
sys.path.append("..")
from plot import *
from control_utils import gmm_log_likelihood
from training import Training_Base_Class
import pickle


class BPTT_cont(Training_Base_Class):
    """ BPPT algorithm tailored for control on the DEP dataset."""

    def __init__(self, args: Namespace, model: nn.Module, train_set: Dataset, test_set: Dataset):

        super(BPTT_cont, self).__init__(args, model, train_set, test_set)

    def train(self):
        print("Training...")

        best_test_loss_x = tc.tensor(tc.inf)
        best_test_loss_total = tc.tensor(tc.inf)
        last_save_epoch_x = 0
        last_save_epoch_total = 0
        best_measures = {}

        # compute kernel of the decoder entries where mu is zero
        self.model.control_model.update_kernel(
            self.model.observation_model.decoder)

        # load feature specific variances to use in loss
        explained_var = tc.as_tensor(np.load(
            self.args.explained_var_path, allow_pickle=True)).to(self.args.device).float()

        for epoch in range(1, self.args.epochs + 1):
            time_start = time.time()
            self.model.train()

            for X_true, S, R in self.train_data_loader:
                X_true, S, R = X_true.to(self.args.device), S.to(
                    self.args.device), R.to(self.args.device)

                X_cont, Z_cont, Z_enc, X_enc_dec, U = self.model(X_true, S, R)

                # depending on the control strategy (soft goal / hard goal), the loss is the negative log likelihood of the GMM or the MSE
                # only the last 10 time steps are used for the loss
                if self.args.goal == 0:
                    nll = - gmm_log_likelihood(
                        X_cont[:, -10:].flatten(0, 1), self.model.control_model.gmm_0_weights, self.model.control_model.gmm_0_means, self.model.control_model.gmm_0_covs, tc.sqrt(explained_var))
                    loss_x = nll.mean() / 10000
                elif self.args.goal == 1:
                    nll = - gmm_log_likelihood(
                        X_cont[:, -10:].flatten(0, 1), self.model.control_model.gmm_1_weights, self.model.control_model.gmm_1_means, self.model.control_model.gmm_1_covs, tc.sqrt(explained_var))
                    loss_x = nll.mean() / 10000
                elif self.args.goal == 'state':
                    loss_x, _ = self.loss(
                        X_true[:, -10:], X_cont[:, -10:], Z_enc[:, -10:], Z_cont[:, -10:], X_enc_dec[:, -10:], weights=tc.sqrt(explained_var))

                # control energy loss
                regularization_loss = (
                    U**2 * explained_var).sum(axis=(1, 2)).mean()

                loss = loss_x + self.args.lambda_reg_l2 * regularization_loss
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(
                    parameters=self.model.parameters(), max_norm=self.args.gradient_clipping)
                self.optimizer.step()

            # learning rate scheduler step
            self.scheduler.step()

            if epoch % self.args.save_step == 0:
                print("Evaluating...")
                self.model.eval()

                # compute loss
                test_loss_x = self.evaluate_loss(
                    test=True, weights=tc.sqrt(explained_var))
                test_loss = test_loss_x + self.args.lambda_reg_l2 * regularization_loss

                train_loss_x = self.evaluate_loss(
                    test=False, weights=tc.sqrt(explained_var))
                train_loss = train_loss_x + self.args.lambda_reg_l2 * regularization_loss

                # if tensorboard is used, generate whole trials and visualize them
                if self.writer:
                    X_cont_train, eval_data_train, Z_enc_train, Z_cont_train, U_train = [], [], [], [], []
                    X_cont_test, eval_data_test, Z_enc_test, Z_cont_test, U_test = [], [], [], [], []

                    # loop over train and test set
                    for data_set, X_cont_, eval_data_, Z_enc_, Z_cont_, U_ in [(self.train_set, X_cont_train, eval_data_train, Z_enc_train, Z_cont_train, U_train),
                                                                               (self.test_set, X_cont_test, eval_data_test, Z_enc_test, Z_cont_test, U_test)]:
                        T = 1000
                        # loop over potential trials
                        for eval_data, eval_inputs, eval_artifacts in data_set.get_slice(T):
                            eval_data, eval_inputs, eval_artifacts = (eval_data.to(self.args.device).unsqueeze(0),
                                                                      eval_inputs.to(
                                self.args.device).unsqueeze(0),
                                eval_artifacts.to(self.args.device).unsqueeze(0))
                            # generate trajectory
                            X_cont, Z_cont, Z_enc, _, U = self.model(
                                eval_data, eval_inputs, eval_artifacts)
                            eval_data, Z_enc, X_cont, Z_cont, U = eval_data.detach().cpu().squeeze(), Z_enc.detach().cpu().squeeze(
                            ), X_cont.detach().cpu().squeeze(), Z_cont.detach().cpu().squeeze(), U.detach().cpu().squeeze()
                            X_cont_.append(X_cont)
                            eval_data_.append(eval_data)
                            Z_enc_.append(Z_enc)
                            Z_cont_.append(Z_cont)
                            U_.append(U)

                    losses = {'Loss/train_x': train_loss_x.half(), 'Loss/train_total': train_loss.half(), 'Loss/test_total': test_loss.half(),
                              'Loss/test_x': test_loss_x.half(), 'Loss/regularization': regularization_loss.half()}
                    metrics = {}

                    # store figures more rarely to save memory
                    if (epoch - max(last_save_epoch_x, last_save_epoch_total) > (5 * self.args.save_step)) and test_loss_x < best_test_loss_x:
                        figures = {'Generated vs Ground Truth (test)': generated_vs_gt_plot(X_cont_test[0], eval_data_test[0]), 'Control (test)': time_series_plot(U_test[0][:, np.array(self.args.cont_regions) * 3]),
                                   'Generated vs Ground Truth (train)': generated_vs_gt_plot(X_cont_train[0], eval_data_train[0]), 'Control (train)': time_series_plot(U_train[0][:, np.array(self.args.cont_regions) * 3])
                                   }
                    else:
                        figures = {}
                    self.logging_step(epoch, losses, metrics, figures)

                # save model if losses improved
                if test_loss_x < best_test_loss_x and epoch > 0.10 * self.args.epochs:
                    best_test_loss_x = test_loss_x
                    last_save_epoch_x = epoch
                    tc.save(self.model.state_dict(),
                            f"{self.save_path}/model_{epoch}.pt")
                if test_loss < best_test_loss_total and epoch > 0.10 * self.args.epochs:
                    best_test_loss_total = test_loss
                    last_save_epoch_total = epoch
                    tc.save(self.model.state_dict(),
                            f"{self.save_path}/model_{epoch}.pt")

            if epoch % 50 == 0:
                time_passed = time.time() - time_start
                print("Epoch {} took {:.2} sec. Loss: {:.5f}".format(
                    epoch, time_passed, loss.item()))

            # terminate training if no improvement in 20% of epochs
            if epoch - max(last_save_epoch_total, last_save_epoch_x) > 0.2 * self.args.epochs:
                print("No improvement for 20% of epochs. Terminating training.")
                break

        # save epochs with best measures
        best_measures["Loss/test_x"] = (last_save_epoch_x,
                                        best_test_loss_x.item())
        best_measures["Loss/test_total"] = (last_save_epoch_total,
                                            best_test_loss_total.item())
        with open(os.path.join(self.save_path, "best_epoch.pkl"), 'wb') as f:
            pickle.dump(best_measures, f)

        # final save
        tc.save(self.model.state_dict(), f"{self.save_path}/model_{epoch}.pt")

    @tc.no_grad()
    def evaluate_loss(self, test: bool = False, weights: tc.Tensor = None) -> tuple[tc.Tensor, tc.Tensor, tc.Tensor]:
        """Evaluate the loss on the whole train or test set.
        Args:
            test (bool): If True, evaluate on the test set, else on the train set.
            weights (tc.Tensor, optional): Scaling weights for the loss. Used here to restore the original variance of the data.
        Returns:
            tuple: Average loss_x and loss_z over the whole set.
        """
        data_loader = self.test_data_loader if test else self.train_data_loader

        n_batch = 0
        loss_x = 0
        while n_batch < min(self.args.batches_per_epoch, len(data_loader)):
            X_true, S, R = next(iter(data_loader))
            X_true, S, R = X_true.to(self.args.device), S.to(
                self.args.device), R.to(self.args.device)
            X_cont, Z_cont, Z_enc, X_enc_dec, _ = self.model(X_true, S, R)

            if self.args.goal == 0:
                nll = - gmm_log_likelihood(
                    X_cont[:, -10:].flatten(0, 1), self.model.control_model.gmm_0_weights, self.model.control_model.gmm_0_means, self.model.control_model.gmm_0_covs, weights)
                loss_x_ = nll.mean() / 10000
            elif self.args.goal == 1:
                nll = - gmm_log_likelihood(
                    X_cont[:, -10:].flatten(0, 1), self.model.control_model.gmm_1_weights, self.model.control_model.gmm_1_means, self.model.control_model.gmm_1_covs, weights)
                loss_x_ = nll.mean() / 10000
            elif self.args.goal == 'state':
                loss_x_, _, _ = self.loss(
                    X_true[:, -10:], X_cont[:, -10:], Z_enc[:, -10:], Z_cont[:, -10:], X_enc_dec[:, -10:], weights=weights)

            loss_x += loss_x_
            n_batch += 1
        return loss_x / n_batch
