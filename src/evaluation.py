import torch as tc
from scipy.ndimage import gaussian_filter1d


def comp_correlation(p, q):
    return tc.as_tensor([tc.corrcoef(tc.stack((p[:, n], q[:, n])))[0, 1] for n in range(p.shape[1])]).mean()


def dim_wise_wasserstein_distance(x1, x2):
    """
    Calculate the dimension-wise Wasserstein distance
    of batches of two distribution samples
    Args:
        x1, x2: batch of generated and ground truth trajectories, tensors of shape (N x T x D)
    """
    return tc.abs(tc.sort(x1, dim=1)[0] - tc.sort(x2, dim=1)[0]).mean(dim=(-2))


def sliced_wasserstein_distance(x1, x2, num_projections=1000):
    """
    Calculate the sliced Wasserstein distance
    of batches of two distribution samples
    Args:
        x1, x2: batch of generated and ground truth trajectories, tensors of shape (N x T x D)
        num_projections: number of random projections to use
    """
    # sample random projections
    projections = tc.randn(num_projections, x1.shape[-1], device=x1.device)
    projections /= projections.norm(dim=1, keepdim=True)

    dists = dim_wise_wasserstein_distance(
        (x1 @ projections.T).T, (x2 @ projections.T).T)

    return tc.mean(dists, dim=0)


def comp_kl_divergence(p: tc.Tensor, q: tc.Tensor, dim_subspace=10):
    # use monte carlo sampling for lange dimensions, otherwise use histogram based kl divergence
    if p.shape[-1] > 5:
        dim_subspace = min(dim_subspace, p.shape[-1])
        # compute kl divergence for subspaces for better comparisons between different dimensionalities
        kl_divergence = tc.zeros(p.shape[-1] // dim_subspace)
        max_time_steps = min(p.shape[0], 10000)
        scaling = 0.5
        n_samples = 1000

        for i in range(p.shape[-1] // dim_subspace):
            p_sub = p[:max_time_steps, dim_subspace * i:dim_subspace * (i + 1)]
            q_sub = q[:max_time_steps, dim_subspace * i:dim_subspace * (i + 1)]

            # covariance matrix of the gmms
            p_cov = tc.ones(p_sub.shape[1]).repeat(max_time_steps, 1) * scaling
            q_cov = tc.ones(q_sub.shape[1]).repeat(max_time_steps, 1) * scaling

            t = tc.randint(0, max_time_steps, (n_samples,))

            # sample from the gmm
            p_samples = (p_sub[t] + tc.sqrt(p_cov)[t] *
                         tc.randn((n_samples, dim_subspace))).reshape((n_samples, 1, -1))
            q_samples = (q_sub[t] + tc.sqrt(q_cov)[t] *
                         tc.randn((n_samples, dim_subspace))).reshape((n_samples, 1, -1))

            # get likelihoods of samples
            prior_1 = likelihood_gmm(q_samples, q_sub, tc.sqrt(q_cov))
            prior_2 = likelihood_gmm(p_samples, p_sub, tc.sqrt(p_cov))
            posterior_1 = likelihood_gmm(q_samples, p_sub, tc.sqrt(p_cov))
            posterior_2 = likelihood_gmm(p_samples, q_sub, tc.sqrt(q_cov))
            # remove outliers and compute kl
            kl_mc1 = tc.mean(tc.log(
                prior_1[posterior_1 != 0]) - tc.log(posterior_1[posterior_1 != 0]), dim=0)
            kl_mc2 = tc.mean(tc.log(
                prior_2[posterior_2 != 0]) - tc.log(posterior_2[posterior_2 != 0]), dim=0)

            kl_mc = (kl_mc1 + kl_mc2) / 2

            kl_divergence[i] = kl_mc
        return kl_divergence.mean()
    else:
        n_bins = 30
        smoothing_alpha = 10e-6

        min_, max_ = -2 * q.std(0), 2 * q.std(0)
        hist_gen = compute_histogram(p, n_bins=n_bins, min_=min_, max_=max_)
        hist_true = compute_histogram(q, n_bins=n_bins, min_=min_, max_=max_)

        # normalize to pdf and smooth
        p_gen = (hist_gen + smoothing_alpha) / (hist_gen.sum() +
                                                smoothing_alpha * n_bins ** len(hist_gen.shape))
        p_true = (hist_true + smoothing_alpha) / (hist_true.sum() +
                                                  smoothing_alpha * n_bins ** len(hist_true.shape))

        return (p_true * tc.log(p_true / p_gen)).sum()


def compute_histogram(x, n_bins, min_, max_):
    coordinates = (n_bins * (x - min_) / (max_ - min_)).long()

    # discard outliers
    coord_bigger_zero = coordinates > 0
    coord_smaller_nbins = coordinates < n_bins
    inlier = coord_bigger_zero.all(1) * coord_smaller_nbins.all(1)
    coordinates = coordinates[inlier]

    size_ = tuple(n_bins for _ in range(x.shape[1]))
    indices = tc.ones(coordinates.shape[0], device=coordinates.device)
    if 'cuda' == coordinates.device.type:
        tens = tc.cuda.sparse.FloatTensor
    else:
        tens = tc.sparse.FloatTensor
    return tens(coordinates.t(), indices, size=size_).to_dense()


def likelihood_gmm(z, mu, std):
    T = mu.shape[0]
    mu = mu.reshape((1, T, -1))

    vec = z - mu
    vec = vec.float()
    precision = 1 / (std ** 2)
    precision = tc.diag_embed(precision).float()

    prec_vec = tc.einsum('zij,azj->azi', precision, vec)
    exponent = tc.einsum('abc,abc->ab', vec, prec_vec)
    sqrt_det_of_cov = tc.prod(std, dim=1)
    likelihood = tc.exp(-0.5 * exponent) / sqrt_det_of_cov
    return likelihood.sum(dim=1) / T


def comp_power_spectrum_error(p, q, smoothing_sigma=1.5, high_cutoff_freq=None, fs=None):
    pse_per_dim = tc.zeros(p.shape[-1])

    for dim in range(p.shape[-1]):
        # standardize trajectory and normalize powerspectrum to pdf
        power_spectrum_p = comp_power_spec(
            (p[:, dim] - p[:, dim].mean()) / p[:, dim].std(), smoothing_sigma, high_cutoff_freq, fs)
        power_spectrum_q = comp_power_spec(
            (q[:, dim] - q[:, dim].mean()) / q[:, dim].std(), smoothing_sigma, high_cutoff_freq, fs)

        power_spectrum_p /= power_spectrum_p.sum()
        power_spectrum_q /= power_spectrum_q.sum()

        # hellinger distance
        pse_per_dim[dim] = tc.sqrt(
            1 - tc.sum(tc.sqrt(power_spectrum_p * power_spectrum_q)))

    return pse_per_dim.mean(), pse_per_dim


def comp_power_spec(x, smoothing_sigma, high_cutoff_freq=None, fs=None):
    # ensure length is even
    x = x[:x.shape[0] // 2 * 2]

    fft_real = tc.fft.rfft(x, axis=0)
    psd = tc.abs(fft_real)**2 * 2 / len(x)
    ps_smoothed = tc.as_tensor(gaussian_filter1d(psd, smoothing_sigma, axis=0))

    idx = -1
    if high_cutoff_freq is not None:
        freqs = tc.fft.rfftfreq(len(x), d=1 / fs)
        idx = tc.where(freqs > high_cutoff_freq)[0][0]

    return ps_smoothed[:idx]
