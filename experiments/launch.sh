#!/usr/bin/env bash
set -euo pipefail
for seed in 42 137; do
    for m in 8 16 32 4; do
        for mode in graph eager; do
            python -u -m experiments.launch "$mode" --micro "$m" --seed "$seed"
        done
    done
done
python -m experiments.launch summary
