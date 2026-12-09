"""Generate N Jim config (.toml) files with random injection values.

Everything is copied from the template config, except
  [data.injection_parameters]  every value is drawn from its [prior] distribution (uniform, sine,
                               cosine, power_law), restricted to the range with a margin cut off
                               both sides (default 10% of the width):
                               [min + margin*(max-min), max - margin*(max-min)]
                               t_c and d_L are NOT drawn, they keep the template value.
  [output] dir                 <outdir_data>/<config name>

Config name (read from the template, so it matches what is run). Same naming as generate_runs.py,
with 'template_' in front and no SNR (generate_runs.py adds it):
  template_{detector}_{fast likelihood}_{its params}_{sampler}_{sampler params}_{f_min}_Hz_{f_max}_Hz_Mc_{M_c}.toml
  e.g. template_ET_2L_mult_SwiG_n_live_2000_n_delete_frac_0_5_num_inner_steps_per_dim_1_num_gibbs_sweeps_1_5_Hz_2048_Hz_Mc_1_112247.toml
A counter (_2, _3, ...) is added if two files would get the same name.

Example:
  python generate_injections.py --input template.toml --n 20 \\
      --outdir_config injections --outdir_data data --margin 0.1 --seed 1
"""

import argparse
import json
import re
import tomllib
from pathlib import Path

import numpy as np

FIXED = {"t_c", "d_L"}  # injection parameters that keep the template value
# Priors without min/max in the config: their full range
IMPLICIT_RANGES = {"sine": (0.0, np.pi), "cosine": (-np.pi / 2, np.pi / 2)}
DECIMALS = 6  # rounding of the injection values in the config
# Short names used in the file name (anything not listed keeps its own name)
LIKELIHOOD_ABBREVIATIONS = {"multiband": "mult", "heterodyne": "rel"}
SAMPLER_ABBREVIATIONS = {"blackjax-ns-aw": "NS_AW", "blackjax-swig": "SwiG"}
FAST_LIKELIHOOD_PARAM_LABELS = {"epsilon": "e"}  # key -> short label in the file name


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--input", required=True, help="path to template config file")
    p.add_argument("--n", required=True, type=int, help="number of config files to generate")
    p.add_argument("--outdir_config", required=True, help="directory for the generated configs")
    p.add_argument("--outdir_data", help="parent of the [output] dir (default: same parent as in the template)")
    p.add_argument("--margin", type=float, default=0.1, help="fraction of the prior width cut off each side")
    p.add_argument("--seed", type=int, help="random seed, to reproduce the same set of injections")
    #
    p.add_argument(
        "--spin_restriction",
        action="store_true",
        help="restrict s1_z and s2_z injection ranges to [-0.05, 0.05]",
    )
    args = p.parse_args()
    if args.n < 1:
        p.error("--n must be at least 1")
    if not 0 <= args.margin < 0.5:
        p.error("--margin must be in [0, 0.5)")
    return args


# ---------------------------------------------------------------------------
# Drawing the injection values
# ---------------------------------------------------------------------------
def trimmed_range(name, prior, margin, spin_restriction=False):
    """Prior range with `margin` (fraction of the width) removed from both sides."""
    if spin_restriction and name in {"s1_z", "s2_z"}:
        return -0.05, 0.05
    if "min" in prior and "max" in prior:
        lo, hi = prior["min"], prior["max"]
    elif prior["type"] in IMPLICIT_RANGES:
        lo, hi = IMPLICIT_RANGES[prior["type"]]
    else:
        raise ValueError(f"No range known for prior {name!r} of type {prior['type']!r}.")
    width = hi - lo
    return lo + margin * width, hi - margin * width


def sample_prior(name, prior, margin, rng, spin_restriction=False):
    """One draw from the prior distribution, restricted to the trimmed range (inverse-CDF sampling)."""
    lo, hi = trimmed_range(name, prior, margin, spin_restriction)
    u = rng.random()
    kind = prior["type"]
    if kind == "uniform":
        value = lo + u * (hi - lo)
    elif kind == "sine":  # pdf ~ sin(x), cdf = (1 - cos x) / 2
        a, b = (1 - np.cos(lo)) / 2, (1 - np.cos(hi)) / 2
        value = np.arccos(1 - 2 * (a + u * (b - a)))
    elif kind == "cosine":  # pdf ~ cos(x), cdf = (sin x + 1) / 2
        a, b = (np.sin(lo) + 1) / 2, (np.sin(hi) + 1) / 2
        value = np.arcsin(2 * (a + u * (b - a)) - 1)
    elif kind == "power_law":  # pdf ~ x^alpha
        k = prior["alpha"] + 1
        if k == 0:
            value = lo * (hi / lo) ** u
        else:
            value = (lo**k + u * (hi**k - lo**k)) ** (1 / k)
    else:
        raise ValueError(f"Prior type {kind!r} of {name!r} is not supported.")
    return float(value)


def draw_injection(cfg, rng, margin, spin_restriction=False):
    """One random value for every key of [data.injection_parameters] that is not in FIXED."""
    priors = cfg["prior"]
    values = {}
    for name in cfg["data"]["injection_parameters"]:
        if name in FIXED:
            continue
        if name in priors:
            values[name] = round(
                sample_prior(name, priors[name], margin, rng, spin_restriction),
                DECIMALS,
            )
        elif name == "eta" and "q" in priors:  # the prior is on q, the injection uses eta
            q = sample_prior("q", priors["q"], margin, rng, spin_restriction)
            values[name] = round(q / (1 + q) ** 2, DECIMALS)
        else:
            raise KeyError(f"Injection parameter {name!r} has no prior in the template.")
    return values


# ---------------------------------------------------------------------------
# Editing the TOML text (keeps the comments and layout of the template)
# ---------------------------------------------------------------------------
def set_values(lines, section, values):
    """Replace `key = ...` for every key in `values`, inside [section]. Edits `lines` in place."""
    header = re.compile(r"^\s*\[\s*" + r"\s*\.\s*".join(map(re.escape, section.split("."))) + r"\s*\]\s*(#.*)?$")
    any_header = re.compile(r"^\s*\[")
    start = next((i for i, line in enumerate(lines) if header.match(line)), None)
    if start is None:
        raise KeyError(f"Could not find section [{section}] in the template.")
    end = next((j for j in range(start + 1, len(lines)) if any_header.match(lines[j])), len(lines))

    for key, value in values.items():
        for i in range(start + 1, end):
            if re.match(rf"^\s*{re.escape(key)}\s*=", lines[i]):
                comment = re.search(r"\s#.*$", lines[i])
                lines[i] = f"{key} = {json.dumps(value)}" + (comment.group(0) if comment else "")
                break
        else:
            raise KeyError(f"Could not find '{key}' in [{section}].")


# ---------------------------------------------------------------------------
# Naming
# ---------------------------------------------------------------------------
def fmt_num(x):
    """5.0 -> '5', 0.5 -> '0_5', 2000 -> '2000', 'a-b' -> 'a_b'."""
    if isinstance(x, float) and x.is_integer():
        x = int(x)
    if isinstance(x, str):
        return re.sub(r"[^A-Za-z0-9]+", "_", x).strip("_")
    return str(x).replace(".", "_").replace("-", "m")


def make_stem(cfg, m_c):
    """template_{detector}_{fast likelihood}_{its params}_{sampler}_{sampler params}_{f_min}_Hz_{f_max}_Hz_Mc_{M_c}
    Same as the naming of generate_runs.py, with 'template_' in front and without the SNR
    (generate_runs.py adds it later)."""
    fast = {k: v for k, v in cfg["likelihood"].items() if isinstance(v, dict)}
    fast_name, fast_params = next(iter(fast.items()), ("", {}))
    sampler = cfg["sampler"]
    parts = [
        "template",
        "_".join(cfg["data"]["detectors"]),
        LIKELIHOOD_ABBREVIATIONS.get(fast_name, fast_name),
        *[f"{FAST_LIKELIHOOD_PARAM_LABELS.get(k, k)}_{fmt_num(v)}"
          for k, v in fast_params.items() if not isinstance(v, (dict, list))],
        SAMPLER_ABBREVIATIONS.get(sampler["type"], fmt_num(sampler["type"])),
        *[f"{k}_{fmt_num(v)}" for k, v in sampler.items()
          if k != "type" and not isinstance(v, (dict, list))],
        f"{fmt_num(cfg['likelihood']['f_min'])}_Hz",
        f"{fmt_num(cfg['likelihood']['f_max'])}_Hz",
        f"Mc_{fmt_num(m_c)}",
    ]
    return "_".join(p for p in parts if p)

def main():
    args = parse_args()
    template = Path(args.input).expanduser()
    text = template.read_text()
    cfg = tomllib.loads(text)

    outdir_config = Path(args.outdir_config).expanduser().resolve()
    outdir_config.mkdir(parents=True, exist_ok=True)
    outdir_data = (Path(args.outdir_data).expanduser().resolve() if args.outdir_data
                   else Path(cfg["output"]["dir"]).parent)

    seed = args.seed if args.seed is not None else int(np.random.default_rng().integers(2**32))
    rng = np.random.default_rng(seed)

    for _ in range(args.n):
        injection = draw_injection(cfg, rng, args.margin, args.spin_restriction)
        # never overwrite: add a counter if two files would get the same name
        base = stem = make_stem(cfg, injection["M_c"])
        counter = 2
        while (outdir_config / f"{stem}.toml").exists():
            stem = f"{base}_{counter}"
            counter += 1

        lines = text.splitlines()
        set_values(lines, "data.injection_parameters", injection)
        set_values(lines, "output", {"dir": str(outdir_data / stem)})
        new_text = "\n".join(lines) + "\n"
        tomllib.loads(new_text)  # fail here, not on the cluster, if the file is invalid

        path = outdir_config / f"{stem}.toml"
        path.write_text(new_text)
        print(f"wrote {path}")

    print(f"Done: {args.n} files, seed {seed}")


if __name__ == "__main__":
    main()