import numpy as np
import matplotlib.pyplot as plt
import pickle
import os
from scipy.stats import mannwhitneyu

brain_regions_bil = np.array(['AIns_L', 'AIns_R', 'Amy_L', 'Amy_R', 'DLPFC_L', 'DLPFC_R', 'HPC_L', 'HPC_R', 'NAcc_L', 'NAcc_R', 'PCC_L', 'PCC_R', 'PCu_L',
                              'PCu_R', 'PHG_L', 'PHG_R', 'PIns_L', 'PIns_R', 'sgACC_Ls24', 'sgACC_Rs24', 'sgACC_Ls25', 'sgACC_Rs25'])
brain_regions = np.array(["AIns", "Amy", "DLPFC", "HPC", "NAcc",
                          "PCC", "PCu", "PHG", "PIns", "sgACCs24", "sgACCs25"])

cont_regions = ['[0, 1]', '[2, 3]', '[4, 5]', '[6, 7]', '[8, 9]',
                '[10, 11]', '[12, 13]', '[14, 15]', '[16, 17]', '[18, 19]', '[20, 21]']

subjects_hc = [9001, 9002, 9003, 9004, 9005, 9007, 9008, 9009, 9010, 9011, 9012,
               9013, 9015, 9016, 9017, 9018, 9019, 9020, 9022, 9023, 9024, 9025,
               9026, 9027, 9028, 9029, 9030, 9031, 9032, 9033]
subjects_rmdd = [8001, 8002, 8003, 8004, 8005, 8006, 8007, 8008, 8009, 8010, 8011,
                 8012, 8013, 8014, 8015, 8017, 8018, 8019, 8020, 8021, 8022, 8023,
                 8024, 8026, 8027, 8028, 8029, 8030, 8031, 8032]
subjects_rmdd_medicated = [8010, 8013, 8015, 8021, 8023, 8029, 8031, 8032]

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
rnn_results_path = os.environ.get("FMRI_CONTROL_RNN_RESULTS_ROOT", os.path.join(repo_root, "results", "DEP", "final"))
simulation_results_path = os.environ.get("FMRI_CONTROL_SIMULATION_RESULTS_ROOT", os.path.join(repo_root, "results", "control_experiments"))
control_results_path = os.environ.get("FMRI_CONTROL_CONTROL_RESULTS_ROOT", os.path.join(repo_root, "results", "control"))
data_path = os.environ.get("FMRI_CONTROL_DATA_ROOT", os.path.join(repo_root, "fmri_data"))

experiment_order = np.load(os.path.join(
    data_path, "data/order.pkl"), allow_pickle=True)

subjects_hc_rum_dis = [subject for subject in subjects_hc if experiment_order[subject] == "rum_dis"]
subjects_rmdd_rum_dis = [subject for subject in subjects_rmdd if experiment_order[subject] == "rum_dis"]
subjects_hc_dis_rum = [subject for subject in subjects_hc if experiment_order[subject] == "dis_rum"]
subjects_rmdd_dis_rum = [subject for subject in subjects_rmdd if experiment_order[subject] == "dis_rum"]

fontsize = 18
plt.rcParams.update({
    'font.size': fontsize,
    'axes.labelsize': fontsize,
    'xtick.labelsize': fontsize * 0.9,
    'ytick.labelsize': fontsize * 0.9,
    'legend.fontsize': fontsize * 0.9,
    'axes.titlesize': fontsize,
    'figure.titlesize': fontsize * 1.2,
})
FIG_HEIGHT = 4


def get_control_energy(path, cont_region, subjects, T, D, median=True):
    # load file
    control_energy_all = pickle.load(open(path, "rb"))
    # get control energy for the specified region
    cont_region_mask = np.mean([control_energy_all[key] for key in control_energy_all.keys(
    ) if cont_region in key][0], axis=0) > 1e-5
    # discard first D steps
    discard_D_steps_mask = ([False] * D + [True] * (T - D)) * 160
    # sum control energy over principal components
    control_energy = np.sum([control_energy_all[str(subject) + "_" + cont_region + "_"][discard_D_steps_mask][:, cont_region_mask] for
                             subject in subjects], axis=2)
    if median:
        # reshape control energy to (n_subjects, n_trials, time_steps), sum over time and take median over trials
        control_energy = np.median(np.reshape(
            control_energy, (len(control_energy), 160, T - D)).sum(axis=2), axis=1)
    return control_energy


def get_nll(path, cont_region, subjects, T, D, median=True):
    # load file
    nll_all = pickle.load(open(path, "rb"))
    # discard first D steps
    discard_D_steps_mask = ([False] * D + [True] * (T - D)) * 160
    # select nll for the specified region and subjects
    nll = np.array([nll_all[str(subject) + "_" + cont_region + "_"]
                   [discard_D_steps_mask] for subject in subjects])
    if median:
        # median over inits
        nll = np.median(nll, axis=1)
    return nll


def p_val_to_stars(p_val):
    if p_val < 0.001:
        return '***'
    elif p_val < 0.01:
        return '**'
    elif p_val < 0.05:
        return '*'
    else:
        return ''


def get_inlier_idx(data, m=1.5):
    # compute IQR
    q75, q25 = np.percentile(data, [75, 25], axis=(0))

    inlier_idx = np.array([i for i in range(len(data)) if data[i] < q75 + m * (q75 - q25)
                           and data[i] > q25 - m * (q75 - q25)])
    if len(data) - len(inlier_idx) > 5:
        print("{} outliers removed".format(len(data) - len(inlier_idx)))
    return inlier_idx


def save_fig(fig, name, dpi=300):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    # Get the tight bounding box in figure coordinates (inches)
    bbox = fig.get_tightbbox(renderer).transformed(
        fig.dpi_scale_trans.inverted())
    width_inch, height_inch = bbox.width, bbox.height

    path = "../figures/" + name + "_width_{}_height_{}.svg".format(
        int(width_inch * fig.dpi * 10),
        int(height_inch * fig.dpi * 10))
    fig.savefig(path, bbox_inches='tight', dpi=dpi)
    plt.close(fig)
    print("Figure saved to {}".format(path))


def rank_biserial(group1, group2):
    group1 = np.asarray(group1)
    group2 = np.asarray(group2)

    n1 = len(group1)
    n2 = len(group2)

    U, _ = mannwhitneyu(group1, group2)

    r_rb = 1 - (2 * U) / (n1 * n2)

    return r_rb