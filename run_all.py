"""Reproduce every table and figure from the stored data, block by block and in order.

    python run_all.py                every block
    python run_all.py --only guide   some blocks
"""

import argparse
import time
from collections.abc import Callable
from dataclasses import dataclass

from bank_clustering import animations, checks, examples, guide_numbers, notebook, outcomes, overview, readme_tables


@dataclass(frozen=True)
class Step:
    """One block of the pipeline: its entry point reads the stored data and writes the outputs."""
    name: str
    run: Callable[[], None]
    description: str


STEPS = (
    Step("banks", overview.store_banks, "banks left out and total balance sheet"),
    Step("examples", examples.main, "k-means and components with one and two characteristics"),
    Step("counts", overview.store_counts, "how many groups"),
    Step("groups", overview.store_groups, "characteristics of the banks and profile of every group"),
    Step("components", overview.store_components, "principal components"),
    Step("outcomes", outcomes.main, "failures of every group"),
    Step("checks", checks.main, "other choices, groups of the FDIC and a simple rule"),
    Step("animations", animations.main, "k-means step by step, components and failures"),
    Step("readme", readme_tables.main, "tables of the README"),
    Step("notebook", notebook.main, "walk through the results"),
    Step("guide", guide_numbers.main, "numbers quoted in the guide"),
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", choices=[step.name for step in STEPS], metavar="BLOCK")
    selected = parser.parse_args().only
    for step in STEPS:
        if selected is None or step.name in selected:
            start = time.perf_counter()
            step.run()
            print(f"{step.name}: {step.description} ({time.perf_counter() - start:.1f} s)")


if __name__ == "__main__":
    main()
