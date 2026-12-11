import tomllib
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

from jimgw.cli._config import InjectionDataConfig, PipelineConfig
from jimgw.cli._data import build_data
from jimgw.cli._likelihood import build_likelihood
from jimgw.cli._prior import adapt_prior_for_ns_time, build_prior
from jimgw.cli._waveform import build_waveform
from jimgw.core.single_event.helpers import (
    get_default_likelihood_transforms,
    to_likelihood_space,
)

MIB = 1024**2

# ----------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------

template_config = (
    Path(__file__).resolve().parent.parent
    / "template_config_files"
    / "ET_2L_rel_NS_AW_n_live_2000_5_Hz_snr_30_e_0_005_check.toml"
)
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