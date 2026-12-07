"""Read a comparison only from the verified synthetic evaluation generation."""

from dataclasses import dataclass

import numpy as np

from dashboard.artifacts import Workspace
from dashboard.dvc_evidence import plain_path, same_value
from dashboard.experiment_summary import is_matching
from dashboard.provenance import AppliedConfiguration, Verification
from dashboard.scientific_summary import ScientificReader, read_json
from src.configuration_files import configuration_operation
from src.configuration_yaml import parse_configuration_yaml
from src.utilities.logistic_baseline import (
    ARMS,
    COMPARISON_FILE,
    LOGISTIC_SETTINGS,
    comparison_cohort,
    comparison_metadata,
    logistic_seed,
    score_arm,
)


@dataclass(frozen=True)
class BaselineEvidence:
    """Presentation state for an expected comparison."""

    record: dict | None = None


def read_baseline(
    workspace: Workspace, cycle: int, checked: Verification | None
) -> BaselineEvidence | None:
    """Return a defensive read of the comparison, or its unavailable state."""
    comparison_expected = False
    try:
        with configuration_operation(workspace.params):
            root = workspace.root.resolve()
            applied = plain_path(root, "params.yaml").read_bytes()
            settings = parse_configuration_yaml(applied, source="applied params.yaml")
            evaluation = settings.get("evaluate")
            if (
                not isinstance(evaluation, dict)
                or evaluation.get("logistic_baseline") is not True
            ):
                return None
            comparison_expected = True
            if (
                checked is None
                or checked.stamp is None
                or checked.stamp.controls[0] != applied
                or cycle not in checked.declared_cycles
                or not checked.still_observed(workspace)
            ):
                return BaselineEvidence()
            evidence = dict(checked.stages).get(f"evaluate_cycle_{cycle}")
            if evidence is None or not is_matching(evidence):
                return BaselineEvidence()
            _, settings = AppliedConfiguration.read(applied)
            reader = ScientificReader(root, settings)
            base = reader.base(cycle - 1)
            _, bundle, partition = reader.model(cycle, base)
            reader.calibration(cycle, base, bundle)
            directory = reader.path(f"evaluation/cycle_{cycle}")
            record = read_json(
                reader.path(f"evaluation/cycle_{cycle}/{COMPARISON_FILE}")
            )
            expected = comparison_metadata(
                directory,
                cycle,
                base.raw,
                base.test.split_sha256,
                bundle,
                partition,
                logistic_seed(settings, cycle),
            )
            expected.update(
                comparison_cohort(
                    base.raw,
                    base.test.original_node_indices.numpy(),
                    base.test.sample_ids,
                )
            )
            if not same_value(expected, {key: record[key] for key in expected}):
                return BaselineEvidence()
            iterations = record["iterations"]
            if (
                not isinstance(iterations, list)
                or len(iterations) != 1
                or type(iterations[0]) is not int
                or not 0 <= iterations[0] < LOGISTIC_SETTINGS["max_iter"]
            ):
                return BaselineEvidence()
            expected["iterations"] = iterations
            expected["arms"] = {}
            if expected["status"] == "complete":
                labels = np.asarray(expected["true_labels"])
                support = np.asarray(expected["support"])
                expected["arms"] = {
                    name: score_arm(
                        np.asarray(
                            record["arms"][name]["log_probabilities"], dtype=np.float64
                        ),
                        labels,
                        support,
                    )
                    for name in ARMS
                }
            if same_value(record, expected) and checked.still_observed(workspace):
                return BaselineEvidence(record)
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        OverflowError,
        RuntimeError,
        RecursionError,
    ):
        pass
    return BaselineEvidence() if comparison_expected else None
