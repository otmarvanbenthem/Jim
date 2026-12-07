"This code is based on code found in https://github.com/ThibeauWouters/TurboPE-BNS/"

"""
P-P plot for the ET_2L injection runs (blackjax-swig, IMRPhenomD_NRTidalv2).


Expected layout of DATA_DIR:
    DATA_DIR/
        <run_name_1>/
            config.final.toml   (true values in [data.injection_parameters])
            samples.npz         (one 1D array per parameter name)
        <run_name_2>/
            ...
"""

import os
import pickle
import tomllib  
import numpy as np
from scipy.stats import percentileofscore, uniform, kstest, combine_pvalues
import matplotlib
matplotlib.use("agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from tqdm import tqdm

################
### SETTINGS ###
################

DATA_DIR = "/home/otmar-van-benthem/Documents/DATA/"

OUT_DIR = "/home/otmar-van-benthem/Documents/Jim/Otmar_Thesis/Figures/pp_plot/"

# Set to False if you do not have a LaTeX installation
USE_TEX = True

# True: per parameter, use the one-sided or two-sided credible levels, whichever
#       gives the higher KS p-value (original behaviour of the script).
# False: use only the one-sided credible levels (cleaner statistical test).
PICK_BEST_SIDED = True

fs = 34
matplotlib_params = {"axes.grid": True,
                     "text.usetex": USE_TEX,
                     "font.family": "serif",
                     "ytick.color": "black",
                     "xtick.color": "black",
                     "axes.labelcolor": "black",
                     "axes.edgecolor": "black",
                     "xtick.labelsize": fs,
                     "ytick.labelsize": fs,
                     "axes.labelsize": fs,
                     "legend.fontsize": fs,
                     "legend.title_fontsize": fs,
                     "figure.titlesize": fs}
if USE_TEX:
    matplotlib_params["font.serif"] = ["Times New Roman"]
plt.rcParams.update(matplotlib_params)

# Parameter names as stored in samples.npz (and, apart from q, in the toml)
naming = ['M_c', 'q', 's1_z', 's2_z', 'lambda_1', 'lambda_2', 'd_L',
          't_c', 'phase_c', 'iota', 'psi', 'ra', 'dec']
labels_original = [r'$\mathcal{M}/M_\odot$', r'$q$', r'$\chi_1$', r'$\chi_2$',
                   r'$\Lambda_1$', r'$\Lambda_2$', r'$d_{\rm{L}}/{\rm Mpc}$',
                   r'$t_c$', r'$\phi_c$', r'$\iota$', r'$\psi$', r'$\alpha$', r'$\delta$']

CB_color_cycle = ['#377eb8', '#ff7f00', '#4daf4a',
                  '#f781bf', '#a65628', '#984ea3',
                  '#e41a1c', '#dede00']
my_colors = CB_color_cycle

#################
### UTILITIES ###
#################

def eta_to_q(eta):
    """Symmetric mass ratio -> mass ratio q = m2/m1 <= 1."""
    return ((1 - 2 * eta) - np.sqrt(1 - 4 * eta)) / (2 * eta)

def compute_p_value_kstest(percentiles: dict):
    p_values = {}
    for key, value in percentiles.items():
        _, p_value = kstest(value, uniform.cdf)
        p_values[key] = p_value
    return p_values

def compute_p_value_kstest_dict(percentiles_dict: dict):
    p_values = {}
    for key, value in percentiles_dict.items():
        p_values[key] = compute_p_value_kstest(value)
    return p_values

def get_credible_levels(data_dir: str, save_name: str = "ET", save: bool = True):
    """
    Loop over all run directories in data_dir and compute the credible level of
    the injected value for each parameter.
    """
    levels = {"one_sided": {n: [] for n in naming},
              "two_sided": {n: [] for n in naming}}

    n_used = 0
    for subdir in tqdm(sorted(os.listdir(data_dir))):
        path = os.path.join(data_dir, subdir)
        cfg_file = os.path.join(path, "config.final.toml")
        smp_file = os.path.join(path, "samples.npz")
        if not (os.path.isdir(path) and os.path.exists(cfg_file) and os.path.exists(smp_file)):
            continue

        with open(cfg_file, "rb") as f:
            cfg = tomllib.load(f)
        truth = dict(cfg["data"]["injection_parameters"])
        truth["q"] = eta_to_q(truth["eta"])

        samples = np.load(smp_file)

        for name in naming:
            p = percentileofscore(samples[name], truth[name]) / 100.
            levels["one_sided"][name].append(p)
            levels["two_sided"][name].append(1 - 2 * min(p, 1 - p))
        n_used += 1

    print(f"Used {n_used} injections from {data_dir}")

    if save:
        os.makedirs("./percentiles", exist_ok=True)
        with open(f"./percentiles/credible_levels_dict_{save_name}.pkl", "wb") as f:
            pickle.dump(levels, f)

    return levels

def choose_percentile_dict(percentile_dict):
    """Select the one-sided or two-sided credible levels per parameter."""
    if not PICK_BEST_SIDED:
        return percentile_dict["one_sided"]

    result = {}
    p_values_dict = compute_p_value_kstest_dict(percentile_dict)
    for param_name in naming:
        if p_values_dict["one_sided"][param_name] > p_values_dict["two_sided"][param_name]:
            result[param_name] = percentile_dict["one_sided"][param_name]
        else:
            result[param_name] = percentile_dict["two_sided"][param_name]
    return result

################
### PLOTTING ###
################

def make_cumulative_histogram(data: np.array, nb_bins: int = 100):
    """Cumulative histogram (normalised to end at 1) of data on [0, 1]."""
    h = np.histogram(data, bins=nb_bins, range=(0, 1), density=True)
    return np.cumsum(h[0]) / np.sum(h[0])

def make_uniform_cumulative_histogram(size: tuple, nb_bins: int = 100) -> np.array:
    """
    Cumulative histograms of uniform samples. size = (N, nb_injections).
    Returns an array of shape (N, nb_bins).
    """
    uniform_data = np.random.uniform(size=size)
    cum_hist = [make_cumulative_histogram(data, nb_bins=nb_bins) for data in uniform_data]
    return np.array(cum_hist)

def make_pp_plot(percentile_dict: dict,
                 nb_bins: int = 500,
                 percentile_list: list = [0.68, 0.95, 0.995],
                 save_name: str = "pp_plot",
                 title: str = "",
                 remove_ylabel: bool = False) -> None:
    """Creates a P-P plot from the credible levels."""

    linewidth = 3
    min_alpha = 0.15
    max_alpha = 0.25
    shadow_color = "gray"

    n_dim = len(percentile_dict.keys())
    nb_injections = len(list(percentile_dict.values())[0])

    # Cumulative histograms of uniform samples, for the confidence bands
    print("nb_injections, n_dim")
    print(nb_injections, n_dim)
    N = 10_000
    uniform_histogram = make_uniform_cumulative_histogram((N, nb_injections), nb_bins=nb_bins)

    if isinstance(percentile_list, float):
        percentile_list = [percentile_list]
    percentile_list = [1 - p for p in percentile_list]
    alpha_list = np.linspace(min_alpha, max_alpha, len(percentile_list))
    alpha_list = alpha_list[::-1]

    plt.figure(figsize=(14, 10))
    # Shadow bands
    for percentile, alpha in zip(percentile_list, alpha_list):
        upper_quantile_array = []
        lower_quantile_array = []
        for i in range(nb_bins):
            upper_quantile_array.append(np.quantile(uniform_histogram[:, i], (1 - percentile / 2)))
            lower_quantile_array.append(np.quantile(uniform_histogram[:, i], (percentile / 2)))

        bins = np.linspace(0, 1, nb_bins + 1)
        bins = (bins[1:] + bins[:-1]) / 2
        plt.fill_between(bins, lower_quantile_array, upper_quantile_array,
                         color=shadow_color, alpha=alpha)

    x = np.append(0, bins)

    print("Creating pp-plot . . .")

    pvalues = []
    linestyles = ["-", "--"]
    labels = labels_original

    saved_labels = []
    saved_colors = []
    saved_linestyles = []
    for i, credible_level_list in enumerate(percentile_dict.values()):

        label = labels[i]
        col = my_colors[i % len(my_colors)]
        ls = linestyles[i // len(my_colors)]

        _, p = kstest(credible_level_list, uniform.cdf)
        y = np.append(0, make_cumulative_histogram(credible_level_list, nb_bins=nb_bins))

        this_label = f"{label} (${p:.2f}$)"
        saved_labels.append(this_label)
        saved_colors.append(col)
        saved_linestyles.append(ls)

        plt.plot(x, y, c=col, ls=ls, label=this_label, linewidth=linewidth)
        pvalues.append(p)

    ### Legend: split in upper left and lower right
    upper_left_labels = saved_labels[:6]
    upper_left_colors = saved_colors[:6]
    upper_left_linestyles = saved_linestyles[:6]

    lower_right_labels = saved_labels[6:]
    lower_right_colors = saved_colors[6:]
    lower_right_linestyles = saved_linestyles[6:]

    lw_legend = 3.0
    lower_right_handles = [Line2D([0], [0], color=c, linestyle=l, linewidth=lw_legend)
                           for c, l in zip(lower_right_colors, lower_right_linestyles)]
    upper_left_handles = [Line2D([0], [0], color=c, linestyle=l, linewidth=lw_legend)
                          for c, l in zip(upper_left_colors, upper_left_linestyles)]

    legend_kwargs = {"fontsize": 32,
                     "handlelength": 0.8,
                     "frameon": False,
                     "handletextpad": 0.5}

    eps_x = 0.0175
    eps_y = 0.02
    leg1 = plt.legend(upper_left_handles, upper_left_labels, loc="upper left",
                      bbox_to_anchor=(-eps_x, 1.0 + eps_y), **legend_kwargs)
    leg2 = plt.legend(lower_right_handles, lower_right_labels, loc="lower right",
                      bbox_to_anchor=(1.0 + eps_x, -eps_y), **legend_kwargs)

    plt.gca().add_artist(leg1)
    plt.gca().add_artist(leg2)

    plt.xlabel(r'Credible level')
    plt.ylabel(r'Fraction of injections')
    print("Creating pp-plot, getting p values . . . DONE")

    print("pvalues")
    print(pvalues)
    ptotal = combine_pvalues(pvalues, 'fisher').pvalue
    string_total = f"N = {len(credible_level_list)}, Total p-value: {ptotal:.2f}"
    print(string_total)

    print("Saving pp-plot")
    plt.grid(False)
    plt.title(title, fontsize=34)
    plt.xlim(0.0, 1)
    plt.ylim(0.0001, 1)

    if remove_ylabel:
        ax = plt.gca()
        ax.yaxis.label.set_color('white')
        ax.tick_params(axis='y', which='both', labelcolor='white')

    os.makedirs(os.path.dirname(save_name) or ".", exist_ok=True)
    for ext in [".png", ".pdf"]:
        full_savename = save_name + ext
        print(f"Saving pp-plot to: {full_savename}")
        plt.savefig(full_savename, bbox_inches="tight")

############
### MAIN ###
############

def main():

    compute = True  # no pickles exist yet for this data; set to False to reuse them
    wf_names = ["ET"]
    titles = [r"\texttt{IMRPhenomD\_NRTidalv2}, ET\_2L" if USE_TEX
              else "IMRPhenomD_NRTidalv2, ET_2L"]

    for idx, wf_name in enumerate(wf_names):
        print(f"Run set: {wf_name}")

        if compute:
            result = get_credible_levels(DATA_DIR, save_name=wf_name)
        else:
            with open(f"./percentiles/credible_levels_dict_{wf_name}.pkl", "rb") as f:
                result = pickle.load(f)

        for which, result_values in result.items():
            print("Which: ", which)
            p_values = compute_p_value_kstest(result_values)
            for key, value in p_values.items():
                print(f"{key}: The p-value is {value}")

        print("Choosing which percentile calculation to use . . .")
        result = choose_percentile_dict(result)

        print("Making pp plot . . .")
        make_pp_plot(result,
                     save_name=os.path.join(OUT_DIR, f"pp_plot_{wf_name}"),
                     title=titles[idx],
                     remove_ylabel=False)

if __name__ == "__main__":
    main()