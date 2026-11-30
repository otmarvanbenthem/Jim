"""Generate N Jim template configs (.toml) with random injection values.

Everything is copied from the input template except
  [data.injection_parameters]  drawn at random from the [prior] ranges
  [sampler]                    set by --sampler / --sampler_param
  [output] dir                 <outdir_data>/<file name>

Each value is drawn uniformly from its prior range with a margin cut off both sides
(default 10% of the range width): [min + 0.1*(max-min), max - 0.1*(max-min)].
Exception: d_L keeps the template value (generate_runs.py rescales it to the target SNR).

File name: Mc_{M_c}_{sampler}_{sampler parameters}.toml

Example:
  python generate_injections.py --input template.toml --n 20 --outdir_config injections \\
      --sampler blackjax-swig --sampler_param n_live 4000 --sampler_param num_gibbs_sweeps 2
"""

import argparse
import json
import math
import random
import re
import tomllib
from pathlib import Path

SAMPLER_ABBREVIATIONS = {"blackjax-ns-aw": "NS_AW", "blackjax-swig": "SwiG"}
# Priors without min/max in the config: their full range
IMPLICIT_RANGES = {"sine": (0.0, math.pi), "cosine": (-math.pi / 2, math.pi / 2)}
DECIMALS = 6      # rounding of the injection values in the config
NAME_DECIMALS = 4  # rounding of M_c in the file name
FIXED = {"d_L"}    # injection parameters that keep the template value


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--input", required=True, help="path to template config file")
    p.add_argument("--n", required=True, type=int, help="number of config files to generate")
    p.add_argument("--sampler", required=True, help="sampler type, e.g. blackjax-swig")
    p.add_argument("--sampler_param", action="append", nargs=2, metavar=("KEY", "VALUE"), default=[],
                   help="sampler setting, repeat for several. If --sampler equals the template sampler, "
                        "settings not given keep the template value; otherwise only the given ones are written.")
    p.add_argument("--outdir_config", required=True, help="directory for the generated configs")
    p.add_argument("--outdir_data", help="parent of [output] dir (default: same parent as in the template)")
    p.add_argument("--margin", type=float, default=0.1, help="fraction cut off each side of a prior range")
    p.add_argument("--seed", type=int, help="random seed, to reproduce the same set of injections")
    args = p.parse_args()
    if args.n < 1:
        p.error("--n must be at least 1")
    if not 0 <= args.margin < 0.5:
        p.error("--margin must be in [0, 0.5)")
    return args


# --- injection values ---------------------------------------------------------
def trimmed_range(name, prior, margin):
    if "min" in prior and "max" in prior:
        lo, hi = prior["min"], prior["max"]
    elif prior["type"] in IMPLICIT_RANGES:
        lo, hi = IMPLICIT_RANGES[prior["type"]]
    else:
        raise ValueError(f"No range known for prior {name!r} of type {prior['type']!r}.")
    width = hi - lo
    return lo + margin * width, hi - margin * width


def draw_injection(cfg, rng, margin):
    """One value for every key of [data.injection_parameters] that is not in FIXED."""
    priors = cfg["prior"]
    values = {}
    for name in cfg["data"]["injection_parameters"]:
        if name in FIXED:
            continue
        if name in priors:
            values[name] = round(rng.uniform(*trimmed_range(name, priors[name], margin)), DECIMALS)
        elif name == "eta" and "q" in priors:  # prior is on q, injection uses eta
            q = rng.uniform(*trimmed_range("q", priors["q"], margin))
            values[name] = round(q / (1 + q) ** 2, DECIMALS)
        else:
            raise KeyError(f"Injection parameter {name!r} has no prior in the template.")
    return values


# --- sampler ------------------------------------------------------------------
def parse_value(raw, old):
    """Command-line string -> number, bool, list or string."""
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        return raw
    if type(old) is int and isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def build_sampler(cfg, sampler, params):
    template = cfg["sampler"]
    same = template.get("type") == sampler
    table = dict(template) if same else {"type": sampler}
    for key, raw in params:
        if same and key not in template:
            print(f"Note: '{key}' is not in the template [sampler] table, adding it.")
        table[key] = parse_value(raw, table.get(key))
    return table


# --- editing the TOML text (keeps comments and layout) ------------------------
def section_bounds(lines, section):
    header = re.compile(rf"^\s*\[\s*{re.escape(section)}\s*\]\s*(#.*)?$")
    for start, line in enumerate(lines):
        if header.match(line):
            end = next((j for j in range(start + 1, len(lines))
                        if re.match(r"^\s*\[[^\]\[,]+\]\s*(#.*)?$", lines[j])), len(lines))
            return start, end
    raise KeyError(f"Could not find section [{section}] in the template.")


def set_values(lines, section, values):
    start, end = section_bounds(lines, section)
    for key, value in values.items():
        for i in range(start + 1, end):
            m = re.match(rf"^(\s*{re.escape(key)}\s*=\s*)", lines[i])
            if m:
                comment = re.search(r"\s+#[^\"\]]*$", lines[i])
                lines[i] = m[1] + json.dumps(value) + (comment[0] if comment else "")
                break
        else:
            raise KeyError(f"Could not find '{key}' in [{section}].")


def replace_section(lines, section, values):
    start, end = section_bounds(lines, section)
    body = [f"{k} = {json.dumps(v)}" for k, v in values.items()]
    lines[start + 1:end] = body + [""]


# --- naming -------------------------------------------------------------------
def fmt(x):
    if isinstance(x, float) and x.is_integer():
        x = int(x)
    if isinstance(x, str):
        return re.sub(r"[^A-Za-z0-9]+", "_", x).strip("_")
    return str(x).replace(".", "_").replace("-", "m")


def make_stem(m_c, sampler_table):
    sampler = sampler_table["type"]
    parts = [f"Mc_{m_c:.{NAME_DECIMALS}f}".replace(".", "_"),
             SAMPLER_ABBREVIATIONS.get(sampler, fmt(sampler))]
    parts += [f"{k}_{fmt(v)}" for k, v in sampler_table.items()
              if k != "type" and not isinstance(v, (dict, list))]
    return "_".join(parts)


def main():
    args = parse_args()
    template = Path(args.input).expanduser()
    text = template.read_text()
    cfg = tomllib.loads(text)

    outdir_config = Path(args.outdir_config).expanduser()
    outdir_config.mkdir(parents=True, exist_ok=True)
    outdir_data = (Path(args.outdir_data).expanduser().resolve() if args.outdir_data
                   else Path(cfg["output"]["dir"]).parent)

    seed = args.seed if args.seed is not None else random.randrange(2**32)
    rng = random.Random(seed)
    sampler_table = build_sampler(cfg, args.sampler, args.sampler_param)

    for _ in range(args.n):
        injection = draw_injection(cfg, rng, args.margin)

        # never overwrite: add a counter if two files would get the same name
        base = stem = make_stem(injection["M_c"], sampler_table)
        counter = 2
        while (outdir_config / f"{stem}.toml").exists():
            stem = f"{base}_{counter}"
            counter += 1

        lines = text.splitlines()
        set_values(lines, "data.injection_parameters", injection)
        replace_section(lines, "sampler", sampler_table)
        set_values(lines, "output", {"dir": str(outdir_data / stem)})
        new_text = "\n".join(lines) + "\n"
        tomllib.loads(new_text)  # fail here, not on the cluster, if the file is invalid

        path = outdir_config / f"{stem}.toml"
        path.write_text(new_text)
        print(f"wrote {path}")

    print(f"Done: {args.n} files, seed {seed}")


if __name__ == "__main__":
    main()