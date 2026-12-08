"""Stage 1: simulate every scenario x profile x seed once.

    runs/<profile>/<scenario>/seed_<n>.zip
"""
from pathlib import Path

from emendo.bench import simulate

# SEEDS = range(5)
SEEDS = [34, 42, 69, 420, 58008]

for scenario in sorted(Path("studio/scenarios").glob("*.json")):
    for profile in sorted(Path("studio/profiles").glob("*.json")):
        for seed in SEEDS:
            out = Path("runs", profile.stem, scenario.stem, f"seed_{seed}.zip")
            if out.exists():
                continue
            run = simulate(scenario, profile, seed = seed)
            out.parent.mkdir(parents = True, exist_ok = True)
            run.save(out)