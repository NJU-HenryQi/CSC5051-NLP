# RTX 4090 profiling summary

These measurements come from the original AutoDL study. Profiles ran separately from the timed steps. [Per-run observations](measurements.csv) include throughput and GPU utilization sampled once per second across the whole run. Peak eager allocation is a tensor storage metric. Utilization measures time with a running kernel. Neither establishes memory bandwidth saturation.

## Host submission

At eight sequences per pass, the [joint traces](launch_means.csv) show 15,692 eager launches versus 82 ordinary launches and one graph launch. GPU kernel event counts were 15,693 and 15,695. Mean unprofiled step time fell from 312.96 to 142.91 ms. This supports a submission bottleneck. The difference includes scheduling and allocation effects. It cannot be assigned entirely to CPU time.

## Device time

The [CUDA-only profiles](profile_means.csv) group kernels by name and exclude explicit memcpy and memset from the sum. At 16 and 32 sequences per pass the summed durations were 136.57 and 151.89 ms. Elementwise operations explained 13.37 ms of the 15.32 ms [increase](profile_changes.csv). The shape and operator breakdowns are complementary views of the same work.

[Buffer reuse](reuse_us.csv) lost much of its benefit at larger tensor sizes. At 32, [batch-axis tiling of attention](tiles.csv) improved eager throughput by 5.03% and replay by 5.27%. Tiling also changes kernel shapes and scheduling. Cache hit rates and DRAM throughput were not measured.
