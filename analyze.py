import argparse
import json
from pathlib import Path
from statistics import mean


def first_at(rates, percent):
    threshold = max(rates.values()) * percent / 100
    return min(m for m, rate in rates.items() if rate >= threshold)


def summarize(root, study):
    plan = json.loads(Path("configs/experiment.json").read_text())[study]
    print("mode   micro   seeds   tokens/s    ms/step   train_min    val_loss")
    for mode in plan["modes"]:
        rates = {}
        for m in sorted(plan["micros"]):
            runs = []
            for seed in plan["seeds"]:
                path = root / study / f"s{seed}_m{m}_{mode}" / "summary.json"
                runs.append(json.loads(path.read_text()))
            rates[m] = mean(r["tokens_s"] for r in runs)
            ms = mean(1000 * r["measured_s"] / r["measured_steps"] for r in runs)
            minutes = mean(r["train_s"] for r in runs) / 60
            loss = mean(r["val_loss"] for r in runs)
            print(f"{mode:6} {m:5} {len(runs):7} {rates[m]:10.2f} {ms:10.2f} {minutes:11.2f} {loss:11.6f}")
        print(f"First size reaching 95% of best mean for {mode}: {first_at(rates, 95)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("study", choices=["dispatch", "holdout"])
    parser.add_argument("--root", type=Path, default=Path("results"))
    args = parser.parse_args()
    summarize(args.root, args.study)
