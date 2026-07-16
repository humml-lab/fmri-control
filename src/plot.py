import matplotlib.pyplot as plt

def time_series_plot(ts):
    # plot ground truth and generated signals
    # lower resolution for memory reasons
    dim_x = min(ts.shape[1], 10)

    figure = plt.figure(figsize=(10, 1.5 * dim_x), dpi=30)

    for i in range(dim_x):
        ax = figure.add_subplot(dim_x, 1, i + 1)
        ax.plot(ts[:, i])
    plt.tight_layout()
    return figure

def generated_vs_gt_plot(generated, gt):
    # plot ground truth and generated signals
    # lower resolution for memory reasons
    dim_x = min(generated.shape[1], 10)

    figure = plt.figure(figsize=(10, 1.5 * dim_x), dpi=30)

    for i in range(dim_x):
        ax = figure.add_subplot(dim_x, 1, i + 1)
        ax.plot(gt[:, i], label='Ground Truth')
        ax.plot(generated[:, i], label='Generated')
        ax.legend()
    plt.tight_layout()
    return figure


def plot_coefficients(threshold_mask, coefficients):
    # plot threshold mask and true coefficients
    figure = plt.figure(figsize=(12, 6), dpi=30)
    plt.subplot(1, 2, 1)
    plt.imshow(threshold_mask, cmap='binary')
    plt.title('Threshold mask')
    plt.subplot(1, 2, 2)
    v_max = max((coefficients).max(), (coefficients).max(), key=abs)
    cax = plt.imshow(coefficients, vmin=-v_max, vmax=v_max, cmap='seismic')
    plt.colorbar(cax, ax=plt.gca(), fraction=0.02, pad=0.01)
    plt.title('Coefficients')
    return figure
