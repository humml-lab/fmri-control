import sys
import os
from torch.utils.data import Dataset
from argparse import Namespace
import time
import torch.nn as nn
import numpy as np
from sklearn.metrics import accuracy_score
import torch as tc
sys.path.append(os.path.abspath(
    os.path.join(os.path.dirname(__file__), '../../')))
from src.plot import *
from src.evaluation import *
from src.training import Training_Base_Class
from analyses.spatial_separation.classification_utils import perform_cross_validation


class BPTT_DEP(Training_Base_Class):
    """ BPTT algorithm for training on the DEP dataset."""

    def __init__(self, args: Namespace, model: nn.Module, train_set: Dataset, test_set: Dataset, optuna_trial=None):
        super(BPTT_DEP, self).__init__(
            args, model, train_set, test_set, optuna_trial)

        # decay rate for teacher forcing
        self.alpha_decay = tc.exp(tc.log(tc.Tensor(
            (self.args.alpha_end / self.args.alpha_start, ))) / self.args.epochs).item()

    def train(self):
        print("Training...")

        best_test_klx = tc.inf
        best_accuracy_test = 0
        best_pse = tc.inf
        best_loss_test = tc.inf
        last_save_epoch = 0

        alpha = self.args.alpha_start

        # train SVM classifier to track accuracy of generated data
        clf = perform_cross_validation(np.concatenate((self.train_set.data[0], self.test_set.data[0], self.train_set.data[1], self.test_set.data[1])), np.concatenate(
            (np.zeros(160), np.ones(160))), classifier="svm")[0]

        for epoch in range(1, self.args.epochs + 1):
            time_start = time.time()
            self.model.train()

            n_batch = 0
            while n_batch < min(self.args.batches_per_epoch, len(self.train_data_loader)):
                X_true, S, R = next(iter(self.train_data_loader))
                X_true, S, R = X_true.to(self.args.device), S.to(
                    self.args.device), R.to(self.args.device)

                X_pred, Z_pred, Z_enc, X_enc_dec = self.model(
                    X_true, S, R, alpha)

                loss_x, loss_z, loss_obs = self.loss(
                    X_true, X_pred, Z_enc, Z_pred, X_enc_dec)
                regularization_loss = self.model.latent_model.regularization_loss()
                loss = loss_x + self.args.lambda_z * loss_z + \
                    self.args.lambda_obs_model * loss_obs + regularization_loss

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(
                    parameters=self.model.parameters(), max_norm=self.args.gradient_clipping)
                self.optimizer.step()
                n_batch += 1

            # learning rate scheduler and teacher forcing step
            self.scheduler.step()
            alpha = alpha * self.alpha_decay

            if epoch % self.args.save_step == 0:
                print("Evaluating...")
                self.model.eval()

                # compute loss
                test_loss_x, test_loss_z, test_loss_obs = self.evaluate_loss(
                    test=True)
                test_loss = test_loss_x + self.args.lambda_z * test_loss_z + \
                    self.args.lambda_obs_model * test_loss_obs + regularization_loss

                train_loss_x, train_loss_z, train_loss_obs = self.evaluate_loss(
                    test=False)
                train_loss = train_loss_x + self.args.lambda_z * train_loss_z + \
                    self.args.lambda_obs_model * train_loss_obs + regularization_loss

                X_pred_train, eval_data_train, Z_enc_train, Z_pred_train = [], [], [], []
                X_pred_test, eval_data_test, Z_enc_test, Z_pred_test = [], [], [], []

                # loop over train and test set
                for data_set, X_pred_, eval_data_, Z_enc_, Z_pred_ in [(self.train_set, X_pred_train, eval_data_train, Z_enc_train, Z_pred_train),
                                                                       (self.test_set, X_pred_test, eval_data_test, Z_enc_test, Z_pred_test)]:
                    T = 1000
                    # loop over potential trials
                    for eval_data, eval_inputs, eval_artifacts in data_set.get_slice(T):
                        eval_data, eval_inputs, eval_artifacts = (eval_data.to(self.args.device).unsqueeze(0),
                                                                  eval_inputs.to(
                            self.args.device).unsqueeze(0),
                            eval_artifacts.to(self.args.device).unsqueeze(0))
                        # generate trajectory
                        X_pred, Z_pred, Z_enc, _ = self.model(
                            eval_data, eval_inputs, eval_artifacts, alpha=0)
                        eval_data, Z_enc, X_pred, Z_pred = eval_data.detach().cpu().squeeze(), Z_enc.detach().cpu().squeeze(
                        ), X_pred.detach().cpu().squeeze(), Z_pred.detach().cpu().squeeze()
                        X_pred_.append(X_pred)
                        eval_data_.append(eval_data)
                        Z_enc_.append(Z_enc)
                        Z_pred_.append(Z_pred)

                # concatenate trials for evaluation
                X_pred_train, eval_data_train, Z_enc_train, Z_pred_train = tc.cat(X_pred_train), tc.cat(
                    eval_data_train), tc.cat(Z_enc_train), tc.cat(Z_pred_train)
                X_pred_test, eval_data_test, Z_enc_test, Z_pred_test = tc.cat(X_pred_test), tc.cat(
                    eval_data_test), tc.cat(Z_enc_test), tc.cat(Z_pred_test)

                # compute evaluation measures
                test_corr = comp_correlation(eval_data_test, X_pred_test)
                train_corr = comp_correlation(eval_data_train, X_pred_train)
                pse = (comp_power_spectrum_error(tc.cat((eval_data_train[:120], eval_data_test[:40])), tc.cat((X_pred_train[:120], X_pred_test[:40])), fs=1 / 1.5, high_cutoff_freq=0.2)[0] +
                       comp_power_spectrum_error(tc.cat((eval_data_train[120:], eval_data_test[40:])), tc.cat((X_pred_train[120:], X_pred_test[40:])), fs=1 / 1.5, high_cutoff_freq=0.2)[0]) / 2
                test_klx = comp_kl_divergence(eval_data_test, X_pred_test)
                # test_sl_wasserstein = sliced_wasserstein_distance(eval_data_test, X_pred_test)
                accuracy_train = accuracy_score(
                    [0] * 120 + [1] * 120, clf.predict(X_pred_train))
                accuracy_test = accuracy_score(
                    [0] * 40 + [1] * 40, clf.predict(X_pred_test))

                # if tensorboard is used, track metrics, losses and figures
                if self.writer:

                    losses = {'Loss/train_x': train_loss_x.half(), 'Loss/train_z': train_loss_z.half(), 'Loss/train_obs': train_loss_obs.half(),
                              'Loss/train_total': train_loss.half(), 'Loss/test_total': test_loss.half(), 'Loss/test_x': test_loss_x.half(), 'Loss/regularization': regularization_loss.half()}
                    metrics = {'Correlation/test_corr': test_corr.half(), 'Correlation/train_corr': train_corr.half(),
                               'Power spectrum error/pse': pse.half(),
                               'Accuracy/test_acc': accuracy_test, 'Accuracy/train_acc': accuracy_train,
                               'KL divergence/test_kl': test_klx.half()}
                    # store figures more rarely to save memory
                    if (epoch - last_save_epoch > (5 * self.args.save_step)) and test_loss_x < best_loss_test:
                        figures = {'Generated vs Ground Truth (test)': generated_vs_gt_plot(X_pred_test, eval_data_test), 'Latent vs Encoded (test)': generated_vs_gt_plot(Z_pred_test, Z_enc_test),
                                   'Generated vs Ground Truth (train)': generated_vs_gt_plot(X_pred_train, eval_data_train), 'Latent vs Encoded (train)': generated_vs_gt_plot(Z_pred_train, Z_enc_train)}
                    else:
                        figures = {}

                    # write to tensorboard
                    self.logging_step(epoch, losses, metrics, figures)

                # report to optuna
                if self.optuna_trial:
                    self.optuna_report(
                        test_loss_x.item() + 3 * pse.item(), epoch)

                if test_loss_x < best_loss_test and epoch > 0.05 * self.args.epochs:
                    best_loss_test = test_loss_x
                    last_save_epoch = epoch
                    tc.save(self.model.state_dict(),
                            f"{self.save_path}/model_{epoch}.pt")
                elif test_klx < best_test_klx and epoch > 0.05 * self.args.epochs:
                    best_test_klx = test_klx
                    last_save_epoch = epoch
                    tc.save(self.model.state_dict(),
                            f"{self.save_path}/model_{epoch}.pt")
                elif accuracy_test > best_accuracy_test and epoch > 0.05 * self.args.epochs:
                    best_accuracy_test = accuracy_test
                    last_save_epoch = epoch
                    tc.save(self.model.state_dict(),
                            f"{self.save_path}/model_{epoch}.pt")
                elif pse < best_pse and epoch > 0.05 * self.args.epochs:
                    best_pse = pse
                    last_save_epoch = epoch
                    tc.save(self.model.state_dict(),
                            f"{self.save_path}/model_{epoch}.pt")

            if epoch % 50 == 0:
                time_passed = time.time() - time_start
                print("Epoch {} took {:.2} sec. Loss: {:.5f}, tf-alpha: {:.5}".format(epoch,
                      time_passed, loss, alpha))

            # terminate training if no improvement in 20% of epochs
            if epoch - last_save_epoch > 0.2 * self.args.epochs and not self.optuna_trial:
                print("No improvement for 20% of epochs. Terminating training.")
                break

        # final save
        tc.save(self.model.state_dict(), f"{self.save_path}/model_{epoch}.pt")

        return test_loss_x.item() + 3 * pse.item()
