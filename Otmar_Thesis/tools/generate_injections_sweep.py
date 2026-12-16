"""Generate Jim config (.toml) and SLURM job (.sh) files for random injections, detectors,
SNRs, sampler parameters and fast likelihood parameters.

Must sit in the same folder as generate_runs.py, generate_injections.py and tools.py.

Injections are drawn from INJECTION_PRIOR below (the priors of template_ET_2L_mult_SwiG.toml),
NOT from the [prior] of the template. The same --seed therefore gives the same injections for
every template, sampler and sweep, and injection k does not change when --n is increased.
(--margin and --spin_restriction do change the injections, so keep them equal between runs.)

The [prior] of the template is still the one used for inference. If an injection falls outside
it, the script stops before writing anything; --replace_prior writes INJECTION_PRIOR into the
generated configs instead.

Example:
  python generate_injections_sweep.py --input template_ET_2L_mult_SwiG.toml \\
      --outdir_data ~/DATA --outdir_config Job_scripts --detectors ET_2L --snr 30 --n 20 \\
      --sampler_param n_live 1000 2000 --sampler_param num_gibbs_sweeps 3 5

Runs whose config file already exists are skipped.
"""

import argparse
import itertools
import tomllib
from pathlib import Path

import numpy as np

import generate_injections as inj
import generate_runs as runs
from tools import get_d_L_for_target_snr

# Priors of template_ET_2L_mult_SwiG.toml. Changing these changes the injections.
INJECTION_PRIOR = {
    "M_c": {"type": "uniform", "min": 1.050, "max": 1.350},
    "q": {"type": "uniform", "min": 0.5, "max": 1.0},
    "s1_z": {"type": "uniform", "min": -0.05, "max": 0.05},
    "s2_z": {"type": "uniform", "min": -0.05, "max": 0.05},
    "iota": {"type": "sine"},
    "d_L": {"type": "power_law", "min": 1.0, "max": 1500.0, "alpha": 2.0},
    "t_c": {"type": "uniform", "min": -0.1, "max": 0.1},
    "phase_c": {"type": "uniform", "min": 0.0, "max": 6.283185307179586},
    "psi": {"type": "uniform", "min": 0.0, "max": 3.141592653589793},
    "ra": {"type": "uniform", "min": 0.0, "max": 6.283185307179586},
    "dec": {"type": "cosine"},
    "lambda_1": {"type": "uniform", "min": 0.0, "max": 5000.0},
    "lambda_2": {"type": "uniform", "min": 0.0, "max": 5000.0},
}
# Fixed draw order, independent of the key order in the template. t_c and d_L are not drawn.
DRAW_ORDER = ["M_c", "eta", "s1_z", "s2_z", "iota", "phase_c", "psi", "ra", "dec",
              "lambda_1", "lambda_2"]

# make_stem lives in generate_injections, so register the SwiG name tag there
inj.SAMPLER_ABBREVIATIONS["blackjax-swig"] = "SwiG"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True, help="path to template config file")
    p.add_argument("--outdir_data", required=True, help="directory for generated data")
    p.add_argument("--outdir_config", required=True, help="directory for config and job files")
    p.add_argument("--detectors", required=True, nargs="+", help="e.g. ET ET_2L")
    p.add_argument("--snr", nargs="+", type=float, default=[30.0], help="e.g. 30 40 50")
    p.add_argument("--n", type=int, required=True, help="number of random injections")
    p.add_argument("--margin", type=float, default=0.1,
                   help="fraction of each prior width cut off at both ends")
    p.add_argument("--seed", type=int, default=42, help="random seed for the injections")
    p.add_argument("--spin_restriction", action="store_true",
                   help="draw s1_z and s2_z from [-0.05, 0.05] without margin")
    p.add_argument("--sampler_param", action="append", nargs="+", default=[],
                   metavar=("KEY", "VALUE"), help="[sampler] key and values to sweep, repeatable")
    p.add_argument("--likelihood_param", action="append", nargs="+", default=[],
                   metavar=("KEY", "VALUE"), help="fast likelihood key and values to sweep, repeatable")
    p.add_argument("--replace_prior", action="store_true",
                   help="write INJECTION_PRIOR into [prior] of the generated configs")
    p.add_argument("--submit", action="store_true", help="submit the jobs")
    args = p.parse_args()
    if args.n < 1:
        p.error("--n must be at least 1")
    if not 0 <= args.margin < 0.5:
        p.error("--margin must be in [0, 0.5)")
    return args


def draw_injections(n, seed, margin, spin_restriction):
    """List of n injection parameter dicts, depending only on the arguments."""
    rng = np.random.default_rng(seed)
    injections = []
    for _ in range(n):
        values = {}
        for name in DRAW_ORDER:
            prior_name = "q" if name == "eta" else name
            x = inj.sample_prior_value(prior_name, INJECTION_PRIOR[prior_name], margin, rng,
                                       spin_restriction)
            if name == "eta":
                x = x / (1 + x) ** 2
            values[name] = round(x, inj.INJECTION_DECIMALS)
        injections.append(values)
    return injections


def outside_prior(values, prior):
    """Descriptions of the values that lie outside the ranges of `prior`."""
    problems = []
    for name, x in values.items():
        key = "q" if name == "eta" else name
        if key not in prior or "min" not in prior[key]:
            continue  # sine / cosine priors cover the full range
        lo, hi = prior[key]["min"], prior[key]["max"]
        if name == "eta":
            lo, hi = lo / (1 + lo) ** 2, hi / (1 + hi) ** 2
        if not lo - 1e-6 <= x <= hi + 1e-6:
            problems.append(f"{name}={x} not in [{lo:g}, {hi:g}]")
    return problems


def time_to_merger(M_c, f_min):
    """Leading-order (Newtonian) signal duration in seconds from f_min, M_c in solar masses."""
    return 5 / 256 * (np.pi * f_min) ** (-8 / 3) * (M_c * 4.925491e-6) ** (-5 / 3)


def replace_prior(config_path):
    """Overwrite the [prior] entries of a generated config with INJECTION_PRIOR."""
    lines = config_path.read_text().splitlines()
    start, end = runs._section_bounds(lines, ["prior"])
    for i in range(start + 1, end):
        name = lines[i].split("=")[0].strip()
        if name in INJECTION_PRIOR:
            entries = ", ".join(f'{k} = "{v}"' if isinstance(v, str) else f"{k} = {v}"
                                for k, v in INJECTION_PRIOR[name].items())
            lines[i] = f"{name} = {{ {entries} }}"
    config_path.write_text("\n".join(lines) + "\n")


def main():
    args = parse_args()
    path_config = Path(args.input).expanduser()
    outdir_data = Path(args.outdir_data).expanduser().resolve()
    outdir_config = Path(args.outdir_config).expanduser().resolve()

    waveform, template_parameters, kwargs, cfg = runs.get_info(path_config)
    sampler_grid = runs.get_sampler_grid(cfg, args.sampler_param)
    likelihood_grid = runs.get_likelihood_grid(cfg, args.likelihood_param)
    injections = draw_injections(args.n, args.seed, args.margin, args.spin_restriction)

    # check all injections before writing or submitting anything
    prior = INJECTION_PRIOR if args.replace_prior else cfg["prior"]
    problems = [f"  injection {i}: {msg}" for i, values in enumerate(injections, 1)
                for msg in outside_prior(values, prior)]
    if problems:
        raise SystemExit(
            f"{len(problems)} injected value(s) lie outside the [prior] of {path_config.name}:\n"
            + "\n".join(problems[:10])
            + "\nNothing was written. Widen the template prior or use --replace_prior."
        )
    longest = max(time_to_merger(v["M_c"], kwargs["f_min"]) for v in injections)
    if longest > kwargs["duration"]:
        print(f"WARNING: the longest signal lasts about {longest:.0f} s from {kwargs['f_min']} Hz, "
              f"but duration = {kwargs['duration']} s in the template.")

    outdir_config.mkdir(parents=True, exist_ok=True)
    skipped = 0
    print(f"Drawing {args.n} injections (seed={args.seed})")
    for number, injection in enumerate(injections, 1):
        parameters = {**template_parameters, **injection}
        injection_cfg = {**cfg, "data": {**cfg["data"], "injection_parameters": parameters}}

        for detector, snr in itertools.product(args.detectors, args.snr):
            d_L = None  # computed only if at least one run is new
            for sampler_params, likelihood_params in itertools.product(sampler_grid, likelihood_grid):
                run_cfg = runs.with_likelihood_params(
                    runs.with_sampler_params(injection_cfg, sampler_params), likelihood_params)
                stem = inj.make_stem(run_cfg, detector, snr, number)
                run_dir = outdir_config / stem
                config_path = run_dir / f"{stem}.toml"

                if config_path.exists():
                    print(f"Skipping, config already exists: {config_path.name}")
                    skipped += 1
                    continue

                if d_L is None:
                    d_L = get_d_L_for_target_snr(detector, waveform, dict(parameters),
                                                 target_snr=snr, **kwargs)
                    if not prior["d_L"]["min"] <= d_L <= prior["d_L"]["max"]:
                        print(f"WARNING: injection {number}, {detector}, SNR {snr}: "
                              f"d_L = {d_L:.1f} Mpc is outside the d_L prior.")

                print(f"Generating injection {number}/{args.n}: detector={detector}, SNR={snr}, "
                      f"sampler: {sampler_params or 'template'}, "
                      f"likelihood: {likelihood_params or 'template'}")
                run_dir.mkdir(parents=True, exist_ok=True)
                runs.write_config_file(path_config, detector, d_L, outdir_data / stem,
                                       config_path, sampler_params, likelihood_params)
                text = config_path.read_text()
                for key, value in injection.items():
                    text = runs._set_value(text, ("data", "injection_parameters", key), value)
                tomllib.loads(text)  # catch invalid TOML before submitting
                config_path.write_text(text)
                if args.replace_prior:
                    replace_prior(config_path)
                runs.write_job_file(config_path, run_dir / f"{stem}.sh", args.submit,
                                    outdir_data / stem)

    if skipped:
        print(f"\nSkipped {skipped} run(s) with an existing config file.")
    if runs.FAILED:
        print("\nThese jobs were NOT submitted:")
        for f in runs.FAILED:
            print(f"  sbatch {f}")


if __name__ == "__main__":
    main()
