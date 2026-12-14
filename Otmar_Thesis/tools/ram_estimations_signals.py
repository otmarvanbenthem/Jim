import sys
import time
import tomllib
from pathlib import Path

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

from jimgw.cli._config import InjectionDataConfig, PipelineConfig
from jimgw.cli._data import build_data
from jimgw.cli._jim import build_jim
from jimgw.cli._likelihood import build_likelihood
from jimgw.cli._prior import adapt_prior_for_ns_time, build_prior
from jimgw.cli._waveform import build_waveform
from jimgw.core.single_event.helpers import (
    get_default_likelihood_transforms,
    get_default_periodic,
    get_default_sample_transforms,
    to_likelihood_space,
)

MIB = 1024**2
BATCH_SIZES = [2**i for i in range(4, 15)]  # 16 ... 16384
REPEATS = 5

# ----------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------

template_config = (
    Path(__file__).resolve().parent.parent
    / "template_config_files"
    / "template_ET_2L_mult_SwiG.toml"
)
# Optional arguments: config path, largest batch size to try
if len(sys.argv) > 1:
    template_config = Path(sys.argv[1])
if len(sys.argv) > 2:
    BATCH_SIZES = [b for b in BATCH_SIZES if b <= int(sys.argv[2])]
with template_config.open("rb") as file:
    config = PipelineConfig.model_validate(tomllib.load(file))

if not isinstance(config.data, InjectionDataConfig):
    raise TypeError("This script requires an injection data config.")

# ----------------------------------------------------------------------
# Build the configured waveform, data, and likelihood
# ----------------------------------------------------------------------

waveform = build_waveform(config.waveform)
ifos = build_data(
    config.data,
    f_min=config.likelihood.f_min,
    f_max=config.likelihood.f_max,
    waveform=waveform,
)
injection_parameters = to_likelihood_space(
    config.data.injection_parameters, ifos, waveform
)

frequencies = ifos[0].data.frequencies
source_polarizations = waveform(frequencies, injection_parameters)
projected_strains = {
    ifo.name: ifo.fd_response(
        ifo.data.frequencies, source_polarizations, injection_parameters
    )
    for ifo in ifos
}

prior_config = config.prior
if config.sampler.type == "blackjax-ns-aw":
    adapted_prior = adapt_prior_for_ns_time(config.prior, config.sampling)
    if adapted_prior is not None:
        prior_config = adapted_prior
prior = build_prior(prior_config)
likelihood_transforms = get_default_likelihood_transforms(
    prior,
    ifos,
    waveform,
    phase_marginalization=config.likelihood.phase_marginalization,
)
likelihood = build_likelihood(
    config.likelihood,
    ifos,
    waveform,
    prior=prior,
    likelihood_transforms=likelihood_transforms,
    data_cfg=config.data,
)

# ----------------------------------------------------------------------
# Sizes
# ----------------------------------------------------------------------

print(f"n_freq = {frequencies.shape[0]}")

polarizations_mib = 0.0
for name, arr in source_polarizations.items():
    size = arr.nbytes / MIB
    polarizations_mib += size
    print(f"Polarization '{name}': {arr.dtype}, {size:.2f} MiB")

projections_mib = 0.0
for name, arr in projected_strains.items():
    size = arr.nbytes / MIB
    projections_mib += size
    print(f"Projected strain ({name}): {arr.dtype}, {size:.2f} MiB")

print(f"Polarizations total: {polarizations_mib:.2f} MiB")
print(f"Projections total:   {projections_mib:.2f} MiB")
print(f"Total:               {polarizations_mib + projections_mib:.2f} MiB")

# ----------------------------------------------------------------------
# Single likelihood-evaluation memory estimate
# ----------------------------------------------------------------------

print(f"Sampler from config: {config.sampler.type}")
if config.sampler.type == "blackjax-swig":
    waveform_cache = likelihood.generate_waveform(injection_parameters)
    compiled_evaluation = jax.jit(likelihood.evaluate_from_waveform).lower(
        injection_parameters, waveform_cache
    ).compile()
else:
    compiled_evaluation = jax.jit(likelihood.evaluate).lower(
        injection_parameters
    ).compile()

memory = compiled_evaluation.memory_analysis()
if memory is None:
    print("XLA memory analysis is unavailable for this backend.")
else:
    memory_mib = {
        "arguments": memory.argument_size_in_bytes / MIB,
        "outputs": memory.output_size_in_bytes / MIB,
        "temporaries": memory.temp_size_in_bytes / MIB,
        "aliases": memory.alias_size_in_bytes / MIB,
    }
    for name, size in memory_mib.items():
        print(f"Likelihood evaluation {name}: {size:.2f} MiB")
    estimated_total_mib = (
        memory.argument_size_in_bytes
        + memory.output_size_in_bytes
        + memory.temp_size_in_bytes
        - memory.alias_size_in_bytes
    ) / MIB
    print(f"Estimated single-evaluation device memory: {estimated_total_mib:.2f} MiB")
# ----------------------------------------------------------------------
# Throughput versus batch size (GPU saturation)
# ----------------------------------------------------------------------

# Build Jim the same way the command-line interface does, so that we time the
# functions and the sampling space that the sampler really uses.
space = {"blackjax-ns-aw": "unit_cube", "blackjax-smc": "unbounded"}.get(
    config.sampler.type, "default"
)
sample_transforms = get_default_sample_transforms(
    prior,
    ifos,
    detector_frame_time=config.sampling.detector_frame_time,
    detector_frame_sky=config.sampling.detector_frame_sky,
    space=space,
)
periodic = get_default_periodic(prior, sample_transforms)
jim = build_jim(
    likelihood, prior, sample_transforms, likelihood_transforms, periodic, config
)

# Distinct prior draws (private Jim method, may change between versions)
pool = jim._draw_initial_positions(jax.random.key(0), max(BATCH_SIZES))


def benchmark(label, fn, make_args):
    """Time jax.vmap(fn) at increasing batch sizes; return {batch: evals/s}."""
    print(f"\n--- {label} ---")
    results = {}
    for batch in BATCH_SIZES:
        try:
            args = jax.block_until_ready(make_args(pool[:batch]))
            compiled = jax.jit(jax.vmap(fn)).lower(*args).compile()
            jax.block_until_ready(compiled(*args))  # warm-up, not timed
            times = []
            for _ in range(REPEATS):
                start = time.perf_counter()
                jax.block_until_ready(compiled(*args))
                times.append(time.perf_counter() - start)
        except Exception as error:
            if "RESOURCE_EXHAUSTED" not in str(error):
                raise
            print(f"batch {batch:6d}: out of device memory")
            break
        seconds = float(np.median(times))
        results[batch] = batch / seconds
        mem = compiled.memory_analysis()
        mem_text = "n/a"
        if mem is not None:
            total = (
                mem.argument_size_in_bytes
                + mem.output_size_in_bytes
                + mem.temp_size_in_bytes
                - mem.alias_size_in_bytes
            )
            mem_text = f"{total / MIB:10.1f} MiB"
        print(
            f"batch {batch:6d}: {seconds * 1e3:10.2f} ms "
            f"{batch / seconds:12.0f} evals/s   memory {mem_text}"
        )
    return results


def report_saturation(results):
    if not results:
        print("No batch size fitted in memory.")
        return
    best = max(results.values())
    knee = min(b for b, rate in results.items() if rate >= 0.9 * best)
    frac = config.sampler.n_delete_frac
    print(f"Peak: {best:.0f} evals/s. 90% of peak reached at batch ~{knee}.")
    print(f"Suggested starting n_live ~ {round(knee / frac)} (n_delete_frac={frac})")
    print(
        f"Your config: n_live={config.sampler.n_live}, "
        f"parallel chains={int(config.sampler.n_live * frac)}"
    )
    if knee == max(results):
        print("This is the largest batch that ran; the true limit may be higher.")


if config.sampler.type == "blackjax-swig":
    build_cache = jim._sampler_backend_kwargs["build_cache"]
    from_cache = jim._sampler_backend_kwargs["log_likelihood_from_cache_fn"]

    full = benchmark(
        "SwiG step that rebuilds the waveform",
        lambda x: from_cache(x, build_cache(x)),
        lambda x: (x,),
    )
    report_saturation(full)

    benchmark(
        "SwiG step that reuses the cached waveform",
        from_cache,
        lambda x: (x, jax.jit(jax.vmap(build_cache))(x)),
    )
    cache = jax.eval_shape(build_cache, pool[0])
    cache_mib = sum(a.size * a.dtype.itemsize for a in jax.tree.leaves(cache)) / MIB
    print(f"\nWaveform cache per chain: {cache_mib:.2f} MiB")
    print("The sampler holds extra cache copies, so leave memory headroom.")
else:
    report_saturation(benchmark("Full likelihood", jim._log_likelihood_fn, lambda x: (x,)))