"""Do the groups change with other choices, and are they better than simpler answers?"""

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from bank_clustering import config
from bank_clustering.components import kept_components
from bank_clustering.groups import fit
from bank_clustering.study import Study, load_study
from bank_clustering.tables import save_csv


def other_choices(study: Study) -> dict[str, float]:
    """Agreement with the groups of the project: 1 if they are the same, 0 if only by chance."""
    scores, table = study.scores.to_numpy(), study.table
    without_clipping = ((table - table.mean()) / table.std(ddof=0)).to_numpy()
    kept = study.positions.iloc[:, :kept_components(study.shares, study.scores)].to_numpy()
    labels = {
        "ward": AgglomerativeClustering(config.GROUPS).fit_predict(scores),
        "components_only": fit(kept, config.GROUPS).labels_,
        "without_clipping": fit(without_clipping, config.GROUPS).labels_,
        "without_standardizing": fit(table.to_numpy(), config.GROUPS).labels_,
    }
    return {name: adjusted_rand_score(study.groups, found) for name, found in labels.items()}


def against_the_fdic(study: Study) -> dict[str, float]:
    """Agreement with the groups of the FDIC, and the highest one reached by groups given at random."""
    generator, official = np.random.default_rng(config.SEED), study.banks["fdic_group"]
    chance = max(normalized_mutual_info_score(official, generator.permutation(study.groups))
                 for _ in range(config.PERMUTATIONS))
    return {"fdic_rand_index": adjusted_rand_score(official, study.groups),
            "fdic_information": normalized_mutual_info_score(official, study.groups),
            "fdic_information_by_chance": chance}


def simple_rule(study: Study) -> dict[str, float]:
    """Failures among the banks with most construction loans, as many as there are in the property group."""
    group = study.groups == "Property and construction"
    chosen = study.table["construction"].nlargest(group.sum()).index
    return {"group_failures": study.failed[group].sum(), "rule_failures": study.failed[chosen].sum(),
            "rule_threshold": study.table.loc[chosen, "construction"].min()}


def main() -> None:
    study = load_study()
    values = other_choices(study) | against_the_fdic(study) | simple_rule(study)
    save_csv(pd.Series(values, name="value").rename_axis("measure"), "checks")
