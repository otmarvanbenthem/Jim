#!/usr/bin/env python3
"""Compare a grid of PE runs (num_inner_steps_per_dim x num_gibbs_sweeps).

  python3 compare_runs.py ~/Documents/DATA --inspect   # show what is in one run folder
  python3 compare_runs.py ~/Documents/DATA             # make table and plots

Reads samples.npz, diagnostics.npz and runtime_seconds.txt from each run folder.
Needs numpy and matplotlib; anesthetic only if the samples are raw dead points.
"""
import argparse
import csv
import re
from pathlib import Path

import numpy as np
from scipy.stats import combine_pvalues, kstest, percentileofscore, uniform
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

PATTERN = re.compile(r"num_inner_steps_per_dim_(\d+)_num_gibbs_sweeps_(\d+)_")
SKIP = {"logl", "logl_birth", "log_likelihood", "log_prior", "log_posterior", "nlive", "weights", "weight", ""}


def run_folders(root):
    """Every folder below root (any depth) that holds samples.npz and a grid-style name."""
    return sorted(p.parent for p in root.rglob("samples.npz") if PATTERN.search(p.parent.name))


def find_result(folder):
    path = folder / "samples.npz"
    return path if path.exists() else None


def read_npz(path):
    """npz file as a dict, unpacking a single saved dictionary if needed."""
    with np.load(path, allow_pickle=True) as data:
        out = {k: data[k] for k in data.files}
    for key, value in list(out.items()):
        if value.dtype == object and value.ndim == 0 and isinstance(value.item(), dict):
            del out[key]
            out.update(value.item())
    return out


def pick(data, *names):
    lower = {k.lower(): k for k in data}
    for name in names:
        if name.lower() in lower:
            return np.asarray(data[lower[name.lower()]])
    return None


def find_key(data, *names):
    """Return the original key matching one of the names, case-insensitively."""
    lower = {k.lower(): k for k in data}
    for name in names:
        if name.lower() in lower:
            return lower[name.lower()]
    return None


def numeric(columns):
    """Keep real-valued 1D columns only."""
    out = {}
    for key, value in columns.items():
        try:
            arr = np.asarray(value)
            if arr.ndim == 1 and arr.dtype.kind in "fiu" and arr.size > 1:
                out[str(key)] = arr.astype(float)
        except ValueError:
            pass
    return out


def load(path):
    """Return (samples dict, metadata dict) for the run containing samples.npz."""
    folder = path.parent
    data = read_npz(path)

    # A 2D sample array with a separate list of parameter names
    names = pick(data, "names", "parameter_names", "param_names", "parameters", "labels", "keys")
    if names is not None:
        for key, value in list(data.items()):
            value = np.asarray(value)
            if value.ndim == 2 and value.shape[1] == names.size:
                data.update({str(n): value[:, i] for i, n in enumerate(names)})
    samples = numeric(data)

    logw = pick(samples, "log_weights", "logwt", "log_weight", "logw")
    logl = pick(samples, "logl", "log_likelihood", "loglikelihood")
    birth = pick(samples, "logl_birth", "log_likelihood_birth", "loglikelihood_birth")
    weights = pick(samples, "weights", "weight")
    if weights is None and logw is not None:
        weights = np.exp(logw - logw.max())
    meta = {}
    if weights is None and logl is not None and birth is not None:
        # Raw nested-sampling dead points: compute the posterior weights
        from anesthetic import NestedSamples
        ns = NestedSamples(dict(samples), logL=logl, logL_birth=birth)
        weights = np.asarray(ns.get_weights(), dtype=float)
        samples = {k: np.asarray(ns[k], dtype=float).ravel() for k in samples}
        meta["log_evidence"] = float(ns.logZ())
        meta["log_evidence_err"] = float(np.std(ns.logZ(200)))

    weight_names = ("weights", "weight", "log_weights", "log_weight", "logwt", "logw")
    samples = {k: v for k, v in samples.items() if k.lower() not in weight_names}
    if weights is not None:
        w = weights / weights.sum()
        n_eff = int(1 / np.sum(w ** 2))
        idx = np.random.default_rng(1).choice(w.size, n_eff, p=w)
        samples = {k: v[idx] for k, v in samples.items() if v.size == w.size}

    diag = {}
    if (folder / "diagnostics.npz").exists():
        diag.update(read_npz(folder / "diagnostics.npz"))
    if (folder / "diagnostics.json").exists():
        import json
        try:
            for k, v in json.load(open(folder / "diagnostics.json")).items():
                try:
                    arr = np.asarray(v, dtype=float)
                    if arr.size:
                        diag.setdefault(k, arr)
                except (TypeError, ValueError):
                    pass
        except ValueError:
            pass
    if diag:
        for target, options in (
                ("log_evidence", ("log_evidence", "logz", "log_z", "logz_mean")),
                ("log_evidence_err", ("log_evidence_err", "logz_err", "log_z_err", "log_z_error", "logz_error", "logz_std"))):
            value = pick(diag, *options)
            if value is None or value.dtype.kind not in "fiu" or value.size == 0:
                continue
            if target == "log_evidence" and value.size > 1:
                meta["log_evidence_err"] = float(value.std())
                meta[target] = float(value.mean())
            else:
                meta[target] = float(value.ravel()[-1])

    runtime = folder / "runtime_seconds.txt"
    if runtime.exists():
        found = re.search(r"[0-9]+(\.[0-9]*)?([eE][+-]?[0-9]+)?", runtime.read_text())
        if found:
            meta["sampling_time"] = float(found.group())

    samples = {k: v[np.isfinite(v)] for k, v in samples.items() if k.lower() not in SKIP}
    # Drop fixed (delta-prior) parameters
    samples = {k: v for k, v in samples.items() if v.size > 1 and np.ptp(v) > 0}
    return samples, meta


ALIASES = {
    "M_c": ("m_c", "mc", "chirp_mass", "mchirp"),
    "q": ("q", "mass_ratio"),
    "d_L": ("d_l", "dl", "luminosity_distance", "distance"),
    "iota": ("iota", "theta_jn", "inclination"),
    "phase_c": ("phase_c", "phi_c", "phase"),
    "psi": ("psi", "polarization"),
    "t_c": ("t_c", "tc", "geocent_time"),
    "ra": ("ra",), "dec": ("dec",), "t_det": ("t_det",),
    "zenith": ("zenith",), "azimuth": ("azimuth",),
    "s1_z": ("s1_z", "chi_1", "chi1"), "s2_z": ("s2_z", "chi_2", "chi2"),
    "lambda_1": ("lambda_1", "lambda1"), "lambda_2": ("lambda_2", "lambda2"),
}


def resolve_detectors(cfg, override=None):
    """Return the detector geometry and detector list, matching plot_corner.py."""
    from jimgw.core.single_event.detector import get_ET, get_ET_2L
    getters = {"ET_2L": get_ET_2L, "ET": get_ET}

    name = override
    if name is None:
        dets = cfg.get("data", {}).get("detectors", [])
        if isinstance(dets, str):
            dets = [dets]
        dets = [str(d).lower() for d in dets]
        text = " ".join(dets)
        if "2l" in text or "et_l" in text or "etl" in text:
            name = "ET_2L"
        elif "et" in dets or "triangle" in text or any(f"et{i}" in dets for i in (1, 2, 3)):
            name = "ET"
        else:
            print("WARNING: could not infer the detector geometry from the config; "
                  "assuming ET_2L. Pass --detectors ET or --detectors ET_2L to set it.")
            name = "ET_2L"
        print(f"Detector geometry: {name} (inferred from config)")
    else:
        print(f"Detector geometry: {name} (from --detectors)")
    return name, getters[name]()


def detector_context(folder, detectors=None):
    """Load the detector geometry and sidereal time used for t_c -> t_det."""
    candidates = sorted(folder.glob("*config*.toml"))
    if not candidates:
        raise FileNotFoundError(f"No config*.toml found in {folder}")

    try:
        import tomllib
    except ImportError:
        import tomli as tomllib
    with open(candidates[0], "rb") as f:
        cfg = tomllib.load(f)

    import jax
    jax.config.update("jax_enable_x64", True)  # before importing jax.numpy/jimgw
    import jax.numpy as jnp
    from jimgw.core.single_event.time_utils import cached_greenwich_mean_sidereal_time

    _, ifos = resolve_detectors(cfg, detectors)
    gmst = cached_greenwich_mean_sidereal_time(cfg["data"]["trigger_time"])
    return cfg, ifos, gmst, jnp, jax


def add_detector_time_posterior(samples, folder, ref_ifo=0, detectors=None,
                                target_name="t_det"):
    """Add t_det samples by transforming aligned t_c, ra and dec posterior samples."""
    existing = find_key(samples, "t_det")
    if existing is not None:
        if existing != target_name:
            samples[target_name] = np.asarray(samples[existing], dtype=float)
        return

    tc_key = find_key(samples, "t_c", "tc", "geocent_time")
    ra_key = find_key(samples, "ra")
    dec_key = find_key(samples, "dec")
    missing = [name for name, key in (("t_c", tc_key), ("ra", ra_key), ("dec", dec_key))
               if key is None]
    if missing:
        raise ValueError("cannot derive t_det; missing posterior column(s): " + ", ".join(missing))

    tc = np.asarray(samples[tc_key], dtype=float)
    ra = np.asarray(samples[ra_key], dtype=float)
    dec = np.asarray(samples[dec_key], dtype=float)
    if tc.ndim != 1 or ra.ndim != 1 or dec.ndim != 1 or not (tc.size == ra.size == dec.size):
        raise ValueError("t_c, ra and dec posterior columns must be aligned 1D arrays of equal length")

    _, ifos, gmst, jnp, jax = detector_context(folder, detectors)
    if not 0 <= ref_ifo < len(ifos):
        raise IndexError(f"--ref-ifo {ref_ifo} is outside the available detector range 0..{len(ifos)-1}")

    # Evaluate the geocenter-to-detector delay for each posterior sky position.
    delay = jax.vmap(
        lambda ra_i, dec_i: ifos[ref_ifo].delay_from_geocenter(ra_i, dec_i, gmst)
    )(jnp.asarray(ra), jnp.asarray(dec))
    delay = np.asarray(delay, dtype=float).reshape(-1)
    if delay.size != tc.size:
        raise ValueError(f"detector-delay calculation returned {delay.size} values for {tc.size} samples")

    samples[target_name] = tc + delay


def read_injection(folder, names=(), samples=None, ref_ifo=0, detectors=None):
    """Truth values in the same space as the samples.

    Uses truths.json if the run wrote one. Otherwise rebuilds them from
    config.final.toml: q from eta, and t_det from t_c for detector ref_ifo
    (needs jimgw, same method as plot_corner.py). zenith/azimuth cannot be
    rebuilt from the config, so they only get a line if truths.json has them.
    """
    truths_file = folder / "truths.json"
    if truths_file.exists():
        import json
        print("Truths from", truths_file)
        return {k: v for k, v in json.load(open(truths_file)).items()
                if isinstance(v, (int, float))}
    candidates = sorted(folder.glob("*config*.toml"))
    if not candidates:
        return {}
    try:
        import tomllib
    except ImportError:
        import tomli as tomllib
    with open(candidates[0], "rb") as f:
        cfg = tomllib.load(f)
    inj = dict(cfg.get("data", {}).get("injection_parameters", {}))
    if "eta" in inj:  # q = m2/m1 <= 1
        eta = inj["eta"]
        inj["q"] = (1 - 2 * eta - np.sqrt(1 - 4 * eta)) / (2 * eta)
    if any(n.lower() == "t_det" for n in names) and "t_det" not in inj:
        try:
            _, ifos, gmst, jnp, _ = detector_context(folder, detectors)
            ra, dec = jnp.float64(inj["ra"]), jnp.float64(inj["dec"])
            cands = [float(inj["t_c"] + ifo.delay_from_geocenter(ra, dec, gmst))
                     for ifo in ifos]
            tname = next(n for n in names if n.lower() == "t_det")
            if samples is not None and tname in samples:
                lo, hi = np.percentile(samples[tname], [1, 99])
                print(f"t_det candidates per detector: {cands}; "
                      f"posterior 1-99%: [{lo:.5f}, {hi:.5f}]")
            inj["t_det"] = cands[ref_ifo]
        except Exception as error:
            print(f"Could not compute t_det truth (needs jimgw): {error}")
    return inj


def truth_for(sample_name, inj):
    key = sample_name.lower()
    for name, aliases in ALIASES.items():
        if key in aliases and name in inj:
            return inj[name]
    return None


def fisher_p_value(samples, truth, pick_best=False):
    """Fisher-combined KS p-value of the injected values' credible levels.

    Same recipe as make_pp_plot.py: per parameter the credible level of the
    injected value (percentile of the truth in the samples), a KS test against
    uniform, then Fisher's method over parameters. Here each run holds ONE
    injection, so every KS test sees a single credible level.
    """
    pvals = []
    for name, values in samples.items():
        value = truth_for(name, truth)
        if value is None:
            continue
        n = len(values)  # keep p away from exactly 0 or 1 (truth outside all samples)
        p = float(np.clip(percentileofscore(values, value) / 100.0, 1 / (n + 1), n / (n + 1)))
        levels = [[p]] if not pick_best else [[p], [1 - 2 * min(p, 1 - p)]]
        pvals.append(max(kstest(l, uniform.cdf).pvalue for l in levels))
    if not pvals:
        return None
    return float(combine_pvalues(np.clip(pvals, 1e-300, 1), "fisher").pvalue)


def shift_sigma(a, b):
    """Difference of posterior means in units of the reference posterior's std."""
    return abs(a.mean() - b.mean()) / b.std()


def noise_floor(ref, n, trials=200):
    """95th percentile of the shift expected from finite sample size alone."""
    rng = np.random.default_rng(2)
    return np.percentile([shift_sigma(rng.choice(ref, n), ref) for _ in range(trials)], 95)


def inspect(root):
    found = run_folders(root)
    if not found:
        raise SystemExit(f"No run folders with samples.npz found below {root}")
    folder = found[0]
    print(folder.name)
    for name in ("samples.npz", "diagnostics.npz"):
        print(f"\n{name}")
        if not (folder / name).exists():
            print("  missing")
            continue
        for key, value in read_npz(folder / name).items():
            value = np.asarray(value)
            text = f"  {key}: shape={value.shape} dtype={value.dtype}"
            if value.size <= 5:
                text += f" value={value.tolist()}"
            print(text)
    if (folder / "diagnostics.json").exists():
        import json
        print("\ndiagnostics.json")
        for key, value in json.load(open(folder / "diagnostics.json")).items():
            text = str(value)
            print(f"  {key}: {text if len(text) < 80 else text[:77] + '...'}")
    runtime = folder / "runtime_seconds.txt"
    print("\nruntime_seconds.txt:", runtime.read_text().strip() if runtime.exists() else "missing")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--inspect", action="store_true")
    parser.add_argument("--reference", nargs=2, type=int, metavar=("STEPS", "SWEEPS"),
                        help="reference run (default: largest steps and sweeps)")
    parser.add_argument("--out", type=Path, default=Path("comparison"))
    parser.add_argument("--reference-dir", type=Path, metavar="DIR",
                        help="use a run outside the grid as reference: a folder with the same "
                             "files (samples.npz, config.final.toml, ...), or a folder holding one such run")
    parser.add_argument("--pick-best-sided", action="store_true",
                        help="per parameter use whichever of the one- or two-sided credible "
                             "levels gives the higher KS p-value, as make_pp_plot.py does")
    parser.add_argument("--ref-ifo", type=int, default=0,
                        help="detector index used for t_det conversion and truth (default 0)")
    parser.add_argument("--detectors", choices=["ET_2L", "ET"], default=None,
                        help="detector geometry for t_det truth (default: infer from config)")
    args = parser.parse_args()
    root = args.data_dir.expanduser()

    if args.inspect:
        return inspect(root)

    runs, folders = {}, {}
    for folder in run_folders(root):
        match = PATTERN.search(folder.name)
        key = (int(match[1]), int(match[2]))
        path = find_result(folder)
        if path is None:
            print(f"steps={key[0]} sweeps={key[1]}: no result file, skipped")
            continue
        try:
            runs[key] = load(path)
            folders[key] = folder
            print(f"steps={key[0]} sweeps={key[1]}: {path.name}")
        except Exception as error:
            print(f"steps={key[0]} sweeps={key[1]}: could not read {path.name}: {error}")
    if not runs:
        raise SystemExit("No runs loaded. Try --inspect.")

    if args.reference_dir:
        base = args.reference_dir.expanduser()
        if (base / "samples.npz").exists():
            ref_folder = base
        else:
            found = sorted(p.parent for p in base.rglob("samples.npz"))
            if len(found) != 1:
                raise SystemExit(f"--reference-dir: expected one run below {base}, found {len(found)}"
                                 + "".join(f"\n  {p}" for p in found[:5]))
            ref_folder = found[0]
        ref_key, ref_label = None, f"reference: {ref_folder.name[:30]}"
        ref_samples, ref_meta = load(ref_folder / "samples.npz")
        ref = ref_samples
    else:
        ref_key = tuple(args.reference) if args.reference else max(runs, key=lambda k: (k[0] * k[1], k))
        if ref_key not in runs:
            raise SystemExit(f"Reference run {ref_key} was not loaded.")
        ref = runs[ref_key][0]
        ref_meta = runs[ref_key][1]
        ref_folder = folders[ref_key]
        ref_label = f"steps {ref_key[0]}, sweeps {ref_key[1]} (reference)"

    # Compare arrival times in the same coordinate. Some runs store detector
    # arrival time (t_det), while others store geocenter time (t_c). When the
    # reference has t_det, derive it for each t_c run using that run's sky samples
    # and detector configuration before computing common parameters or shifts.
    ref_tdet_key = find_key(ref, "t_det")
    if ref_tdet_key is not None:
        for key, (samples, _) in sorted(runs.items()):
            run_tdet_key = find_key(samples, "t_det")
            if run_tdet_key is not None:
                if run_tdet_key != ref_tdet_key:
                    samples[ref_tdet_key] = np.asarray(samples[run_tdet_key], dtype=float)
                continue
            if find_key(samples, "t_c", "tc", "geocent_time") is None:
                continue
            try:
                add_detector_time_posterior(samples, folders[key], args.ref_ifo,
                                            args.detectors, ref_tdet_key)
                print(f"steps={key[0]} sweeps={key[1]}: converted t_c posterior to {ref_tdet_key}")
            except Exception as error:
                print(f"steps={key[0]} sweeps={key[1]}: could not convert t_c to t_det: {error}")

    args.out.mkdir(exist_ok=True)
    print(f"\nReference: {ref_label} ({ref_folder})")

    rows, floors = [], {}
    for key, (samples, meta) in sorted(runs.items()):
        common = [p for p in ref if p in samples]
        div = {p: shift_sigma(samples[p], ref[p]) for p in common}
        worst = max(div, key=div.get) if div and key != ref_key else ""
        row = {"steps_per_dim": key[0], "gibbs_sweeps": key[1],
               "n_samples": min((samples[p].size for p in common), default=0),
               "log_evidence": meta.get("log_evidence"),
               "log_evidence_err": meta.get("log_evidence_err"),
               "sampling_time_s": meta.get("sampling_time"),
               "speedup_vs_reference": (
                   ref_meta.get("sampling_time") / meta["sampling_time"]
                   if ref_meta.get("sampling_time") is not None
                   and meta.get("sampling_time") is not None
                   and meta["sampling_time"] > 0 else None
               ),
               "max_shift_sigma": div.get(worst), "worst_parameter": worst,
               "noise_floor_sigma": None}
        if worst:
            floors[key] = noise_floor(ref[worst], samples[worst].size)
            row["noise_floor_sigma"] = floors[key]
        truth_k = read_injection(folders[key], list(samples), samples,
                                 args.ref_ifo, args.detectors)
        row["fisher_p"] = fisher_p_value(samples, truth_k, args.pick_best_sided)
        for p in ref:
            row[f"shift_{p}"] = div.get(p)
        rows.append(row)

    with open(args.out / "summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

    # One large figure: heatmaps on top, marginals below
    steps = sorted({k[0] for k in runs})
    sweeps = sorted({k[1] for k in runs})
    heat = [("max_shift_sigma", "Max posterior shift vs reference [sigma]"),
            ("log_evidence", "log evidence"),
            ("sampling_time_s", "Sampling time [s]"),
            ("speedup_vs_reference", "Speedup vs reference (×)")]
    # Plot the five non-reference runs with the smallest maximum posterior
    # shift, always overlaid with the reference posterior.
    ranked_rows = sorted(
        (row for row in rows
         if row["max_shift_sigma"] is not None
         and np.isfinite(row["max_shift_sigma"])),
        key=lambda row: row["max_shift_sigma"],
    )
    shown = [
        (row["steps_per_dim"], row["gibbs_sweeps"])
        for row in ranked_rows[:5]
    ]
    print("\nRuns plotted in posterior marginals (lowest max posterior shifts):")
    for key in shown:
        row = next(r for r in rows
                   if r["steps_per_dim"] == key[0]
                   and r["gibbs_sweeps"] == key[1])
        print(f"  steps={key[0]}, sweeps={key[1]}: "
              f"max shift={row['max_shift_sigma']:.4g} sigma")
    truth = (read_injection(ref_folder, list(ref), ref, args.ref_ifo, args.detectors)
             or read_injection(folders[min(runs)], list(ref), ref, args.ref_ifo, args.detectors))
    ncols = 4
    nrows = int(np.ceil(len(ref) / ncols))
    fig = plt.figure(figsize=(5.5 * ncols, 4.8 + 3.6 * nrows), constrained_layout=True)
    gs = fig.add_gridspec(1 + nrows, ncols, height_ratios=[1.35] + [1] * nrows)

    for col, (column, title) in enumerate(heat):
        ax = fig.add_subplot(gs[0, col])
        grid = np.full((len(steps), len(sweeps)), np.nan)
        for row in rows:
            if row[column] is not None:
                grid[steps.index(row["steps_per_dim"]), sweeps.index(row["gibbs_sweeps"])] = row[column]
        if np.isnan(grid).all():
            ax.text(0.5, 0.5, f"{title}\nnot available", ha="center", va="center")
            ax.axis("off")
            continue
        if column == "speedup_vs_reference":
            finite = grid[np.isfinite(grid)]
            vmin, vmax = float(finite.min()), float(finite.max())
            if vmin < 1 and vmax > 1:
                # All values below 1× are red; values above 1× shade from
                # pale yellow (at 1×) to green as the speedup increases.
                threshold = (1 - vmin) / (vmax - vmin)
                epsilon = min(1e-3, (1 - threshold) / 2)
                cmap = LinearSegmentedColormap.from_list(
                    "speedup_red_below_one",
                    [(0.0, "red"), (threshold, "red"),
                     (threshold + epsilon, "#fff2cc"), (1.0, "#238b45")],
                )
            elif vmin < 1:
                # If every available run is slower than the reference, show
                # the whole available grid in red.
                cmap = LinearSegmentedColormap.from_list(
                    "speedup_all_below_one", ["red", "red"]
                )
            else:
                cmap = "viridis"
            image = ax.imshow(grid, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
        else:
            image = ax.imshow(grid, origin="lower")
        for (i, j), v in np.ndenumerate(grid):
            if np.isfinite(v):
                ax.text(j, i, f"{v:.3g}", ha="center", va="center", fontsize=8,
                        bbox=dict(facecolor="white", alpha=0.7, lw=0))
        ax.set(xticks=range(len(sweeps)), xticklabels=sweeps, yticks=range(len(steps)),
               yticklabels=steps, xlabel="Gibbs sweeps", ylabel="Inner steps per dim",
               title=title)
        fig.colorbar(image, ax=ax)

    missing, first = [], next(iter(ref))
    for n, p in enumerate(ref):
        ax = fig.add_subplot(gs[1 + n // ncols, n % ncols])
        if p in ref:
            ax.hist(ref[p], bins=50, density=True, histtype="stepfilled", color="gray",
                    alpha=0.35, label=ref_label)
        for k in shown:
            if p in runs[k][0]:
                ax.hist(runs[k][0][p], bins=50, density=True, histtype="step",
                        label=f"steps {k[0]}, sweeps {k[1]}")
        value = truth_for(p, truth)
        if value is None:
            missing.append(p)
        else:
            ax.axvline(value, color="black", ls="--", lw=1.2, label="injection")
        ax.set_xlabel(p)
        ax.set_yticks([])
        if n == 0:
            ax.legend(fontsize=7)
    fig.savefig(args.out / "comparison_all.png", dpi=130)
    plt.close(fig)
    if not truth:
        print("No truths.json or config*.toml found in the reference folder.")
    elif missing:
        print("No injection value drawn for:", ", ".join(missing))
    print(f"\nWritten to {args.out.resolve()}")


if __name__ == "__main__":
    main()