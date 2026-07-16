import torch as tc
import numpy as np


def gmm_mse(X: tc.Tensor, gmm_weights: tc.Tensor, means: tc.Tensor, scaling: tc.Tensor = None) -> tc.Tensor:
    if scaling is not None:
        means = means * scaling
        X = X * scaling

    n_components = gmm_weights.shape[0]
    diff = 0
    for i in range(n_components):
        diff += gmm_weights[i] * (X - means[i])**2
    return diff


def gmm_log_likelihood(X: tc.Tensor, gmm_weights: tc.Tensor, means: tc.Tensor, covariances: tc.Tensor, scaling: tc.Tensor = None) -> tc.Tensor:
    """   Compute the log-likelihood of the data under a Gaussian Mixture Model (GMM).
    Args:
        X (tc.Tensor): Input data, shape (n_samples, n_features).
        gmm_weights (tc.Tensor): Mixture weights, shape (n_components,).
        means (tc.Tensor): Means of the GMM components, shape (n_components, n_features).
        covariances (tc.Tensor): Covariance matrices of the GMM components, shape (n_components, n_features, n_features).
        scaling (tc.Tensor, optional): Scaling factors for the features, shape (n_features,). Defaults to None.

    Returns:
        tc.Tensor: Log-likelihood of the data, shape (n_samples,).
    """

    if scaling is not None:
        covariances = tc.einsum(
            'ij, kjl, lm -> kim', tc.diag(scaling), covariances, tc.diag(scaling))
        means = means * scaling
        X = X * scaling

    n_features = means.shape[1]

    # Compute the determinant and inverse of each covariance matrix
    log_det_covs = tc.logdet(covariances)  # shape (n_components,)
    # shape (n_components, n_features, n_features)
    inv_covs = tc.inverse(covariances)

    # Compute the normalization constant for each component
    # shape (n_components,)
    norm_const = -0.5 * \
        (n_features * tc.log(tc.tensor(2 * tc.pi)) + log_det_covs)
    # Compute the differences between each sample and each component mean
    # shape (n_samples, n_components, n_features)
    diff = (X.unsqueeze(1) - means).transpose(0, 1)
    # Compute the Mahalanobis distance for each component and each sample
    # shape (n_samples, n_components)
    # clip inv_covs to avoid numerical instability
    # inv_covs = tc.clip(inv_covs, -1e6, 1e6)
    mahalanobis_dist = tc.einsum('ijk,ikl,ijl->ij', diff, inv_covs, diff)

    # Compute the log probability for each component and each sample
    # shape (n_samples, n_components)
    log_probs = norm_const - 0.5 * mahalanobis_dist.transpose(0, 1)

    # Apply the mixture weights
    # shape (n_samples, n_components)
    weighted_log_probs = tc.log(gmm_weights) + log_probs

    # Use log-sum-exp to compute the total log-likelihood for each sample
    log_likelihood = tc.logsumexp(
        weighted_log_probs, dim=1)  # shape (n_samples,)

    return log_likelihood


def gmm_log_likelihood_mar(X: tc.tensor, gmm_weights: tc.Tensor, means: tc.Tensor, covariances: tc.Tensor, scaling: tc.Tensor = None):
    """
    Compute the marginalized log-likelihood for all dimensions of the input.
    """
    if scaling is not None:
        covariances = tc.einsum(
            'ij, kjl, lm -> kim', tc.diag(scaling), covariances, tc.diag(scaling))
        means = means * scaling
        X = X * scaling

    n_components = gmm_weights.shape[0]
    n_dimensions = X.shape[1]
    n_samples = X.shape[0]

    # Preallocate space for the log-likelihood contributions for each component
    log_likelihoods = tc.zeros(
        (n_components, n_samples, n_dimensions), device=X.device)

    for k in range(n_components):
        # Extract mean and variance for all dimensions for component k
        means_k = means[k]  # Shape: (n_dimensions,)
        variances_k = tc.diag(covariances[k])  # Extract diagonal variances

        # Compute log PDF for all dimensions simultaneously
        log_pdf_k = (
            -0.5 * tc.log(2 * tc.pi * variances_k)  # Normalization term
            - 0.5 * ((X - means_k) ** 2) / variances_k  # Exponent term
        )

        # Sum contributions from all dimensions to get marginal likelihood per dimension
        log_likelihoods[k] = tc.log(gmm_weights[k]) + log_pdf_k

    # Use the log-sum-exp trick for numerical stability across components
    # Maximum over components for each dimension
    max_log_likelihoods = tc.max(log_likelihoods, axis=0)[0]
    log_marginal_likelihoods = (
        max_log_likelihoods +
        tc.log(tc.sum(tc.exp(log_likelihoods - max_log_likelihoods), axis=0))
    )

    return log_marginal_likelihoods


def gmm_log_likelihood_mar_groups(X: tc.tensor, gmm_weights: tc.Tensor, means: tc.Tensor, covariances: tc.Tensor, groups: list, scaling: tc.Tensor = None):
    """
    Compute the marginalized log-likelihood for specified groups of dimensions.

    Args:
    - gmm: Trained sklearn GaussianMixture model.
    - x: Input sample, shape (D,).
    - groups: List of groups, where each group is a list of dimension indices.

    Returns:
    - log_marginal_likelihoods: List of log-marginalized likelihoods for each group.
    """
    if scaling is not None:
        covariances = tc.einsum(
            'ij, kjl, lm -> kim', tc.diag(scaling), covariances, tc.diag(scaling))
        means = means * scaling
        X = X * scaling

    n_components = gmm_weights.shape[0]
    n_samples = X.shape[0]
    log_marginal_likelihoods = tc.zeros((n_samples, len(groups)))

    for i, group in enumerate(groups):
        # Extract the relevant dimensions for this group
        x_group = X[..., group]
        log_likelihoods = tc.zeros((n_components, n_samples))

        for k in range(n_components):
            # Extract the mean and covariance for the group in component k
            mean_k_group = means[k][group]  # Shape: (len(group),)
            # Sub-matrix for the group
            cov_k_group = covariances[k][np.ix_(group, group)]

            # Compute multivariate Gaussian PDF for this group
            det_cov_k = tc.linalg.det(cov_k_group)
            inv_cov_k = tc.linalg.inv(cov_k_group)
            norm_term = -0.5 * \
                len(group) * tc.log(tc.as_tensor(2 * tc.pi)) - \
                0.5 * tc.log(det_cov_k)
            exp_term = -0.5 * \
                tc.einsum('ij,jk,ki->i', x_group - mean_k_group,
                          inv_cov_k, (x_group - mean_k_group).T)
            log_pdf_k = norm_term + exp_term

            # Combine with the log weight of the component
            log_likelihoods[k] = tc.log(gmm_weights[k]) + log_pdf_k

        # Use the log-sum-exp trick for numerical stability
        max_log_likelihood = tc.max(log_likelihoods, axis=0)[0]
        log_marginal_likelihood = (
            max_log_likelihood +
            tc.log(sum(tc.exp(log_l - max_log_likelihood)
                   for log_l in log_likelihoods))
        )
        log_marginal_likelihoods[:, i] = log_marginal_likelihood

    return log_marginal_likelihoods
