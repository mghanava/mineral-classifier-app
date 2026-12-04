"""Publish and verify local model, preprocessing and calibration artifacts."""

import hashlib
import json
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import numpy as np
import torch
from torch.nn import Module
from torch_geometric.data import Data

from src.utilities.graph_protocol import graph_digest, json_digest, verify_graph
from src.utilities.preprocessing import (
    FittedPreprocessing,
    RawDataset,
    TrainingPartition,
    load_preprocessing,
    save_preprocessing,
)
from src.utilities.raw_graphs import (
    build_development_graph,
    development_rows,
    graph_split_digest,
)
from src.utilities.training_schedule import FoldTrainingResult, final_training_plan

GRAPH_BINDING = "graph_binding.json"
DEVELOPMENT_GRAPH = "development_graph.npz"
_GRAPH_SCHEMA_VERSION = 1
_GRAPH_FIELDS = (
    "original_node_indices",
    "coordinates",
    "edge_index",
    "edge_weight",
    "edge_attr",
    "edge_distance",
)
CALIBRATION_BINDING = "calibration_binding.json"


def publish_model(
    directory: Path,
    model: Module,
    state: FittedPreprocessing,
    settings: dict,
    development: Data,
    training: dict,
) -> None:
    """Publish the model and preprocessing with their graph binding last."""
    _verify_training(training, state)
    verify_graph(development, settings["protocol"], "development")
    rows = development.original_node_indices.numpy()
    partition = TrainingPartition(development.dataset_sha256, None, rows)
    if (
        partition.partition_sha256 != state.partition_sha256
        or len(rows) != training["observation_count"]
    ):
        raise ValueError("Development graph does not match fitted preprocessing.")
    with TemporaryDirectory(dir=directory) as temporary:
        weights = Path(temporary) / "model.pt"
        sidecar = weights.with_name("preprocessing.json")
        torch.save(model.state_dict(), weights)
        save_preprocessing(sidecar, state, weights)
        graph = weights.with_name(GRAPH_BINDING)
        saved_graph = weights.with_name(DEVELOPMENT_GRAPH)
        np.savez(
            saved_graph,
            version=np.array(_GRAPH_SCHEMA_VERSION, dtype=np.int64),
            **{key: development[key].numpy() for key in _GRAPH_FIELDS},
        )
        binding = {
            "version": 3,
            "training": training,
            "settings": settings,
            "training_graph_sha256": development.graph_sha256,
            "development_graph_sha256": hashlib.sha256(
                saved_graph.read_bytes()
            ).hexdigest(),
            "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
            "preprocessing_sha256": hashlib.sha256(sidecar.read_bytes()).hexdigest(),
        }
        graph.write_text(
            json.dumps(binding, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        weights.replace(directory / weights.name)
        sidecar.replace(directory / sidecar.name)
        saved_graph.replace(directory / saved_graph.name)
        graph.replace(directory / graph.name)


def _read_artifact(path: Path, recovery: str) -> bytes:
    try:
        return path.read_bytes()
    except OSError as exc:
        raise ValueError(f"Cannot read required artifact {path}. {recovery}") from exc


def _verify_training(training: dict, state: FittedPreprocessing) -> None:
    try:
        if (
            state.fold_index is not None
            or training["strategy"] != "full_development_pool"
            or training["dataset_sha256"] != state.dataset_sha256
            or training["partition_sha256"] != state.partition_sha256
            or type(training["observation_count"]) is not int
            or training["observation_count"] < 1
        ):
            raise ValueError("Training population does not match preprocessing.")
        folds = [FoldTrainingResult(**fold) for fold in training["cv_folds"]]
        plan = final_training_plan(folds, training["epoch_budget"])
        if json_digest({key: training[key] for key in plan}) != json_digest(plan):
            raise ValueError(
                "Training duration or schedule does not match CV diagnostics."
            )
    except (KeyError, OverflowError, TypeError, ValueError) as exc:
        raise ValueError(
            f"Invalid development-pool training provenance. Retrain the final model: {exc}"
        ) from exc


def read_model_bundle(
    directory: Path,
    feature_names: tuple[str, ...],
    class_names: tuple[str, ...],
    protocol: dict,
    *,
    settings: dict | None = None,
) -> tuple[FittedPreprocessing, dict[str, str | int], bytes]:
    """Verify the exact checkpoint and sidecar bytes without loading a model."""
    weights = _read_artifact(
        directory / "model.pt", "Retrain the development-pool model."
    )
    sidecar = _read_artifact(
        directory / "preprocessing.json", "Retrain the development-pool model."
    )
    state = load_preprocessing(
        sidecar, weights, feature_names=feature_names, class_names=class_names
    )
    digests = {
        "weights_sha256": hashlib.sha256(weights).hexdigest(),
        "preprocessing_sha256": hashlib.sha256(sidecar).hexdigest(),
    }
    payload = _read_artifact(
        directory / GRAPH_BINDING, "Retrain using independent graphs."
    )
    try:
        binding = json.loads(payload)
    except ValueError as exc:
        raise ValueError(
            "Malformed model graph binding. Retrain using independent graphs."
        ) from exc
    version = binding.get("version") if isinstance(binding, dict) else None
    expected = {"version", "settings", "training_graph_sha256", "training", *digests}
    if version == 3:
        expected.add("development_graph_sha256")
    if (
        type(version) is not int
        or version not in (2, 3)
        or binding.keys() != expected
        or any(binding[key] != value for key, value in digests.items())
    ):
        raise ValueError(
            "Model graph binding is stale or incompatible. Retrain using independent graphs."
        )
    saved = binding["settings"]
    training_graph = binding["training_graph_sha256"]
    if (
        not isinstance(saved, dict)
        or saved.get("protocol") != protocol
        or (settings is not None and saved != settings)
        or not isinstance(training_graph, str)
        or len(training_graph) != 64
        or any(char not in "0123456789abcdef" for char in training_graph)
    ):
        raise ValueError(
            "Model graph protocol does not match the requested graph settings. Use a matching bundle."
        )
    training = binding["training"]
    _verify_training(training, state)
    digests.update(
        training_strategy=training["strategy"],
        training_observation_count=training["observation_count"],
        graph_binding_sha256=hashlib.sha256(payload).hexdigest(),
        graph_protocol_sha256=json_digest(protocol),
        training_graph_sha256=training_graph,
    )
    if version == 3:
        expected_hash = binding["development_graph_sha256"]
        _read_development_graph(directory, expected_hash)
        digests["development_graph_sha256"] = expected_hash
    return state, digests, weights


def _read_development_graph(directory: Path, expected_hash: str) -> bytes:
    recovery = "Restore the matching DVC output or retrain for this cycle."
    payload = _read_artifact(directory / DEVELOPMENT_GRAPH, recovery)
    if hashlib.sha256(payload).hexdigest() != expected_hash:
        raise ValueError(f"Development graph sidecar digest mismatch. {recovery}")
    return payload


def _saved_graph(
    payload: bytes, raw: RawDataset, rows: np.ndarray, protocol: dict
) -> Data:
    """Decode the numeric archive and bind its arrays to canonical parent metadata."""
    try:
        with np.load(BytesIO(payload), allow_pickle=False) as saved:
            if sorted(saved.files) != sorted(("version", *_GRAPH_FIELDS)):
                raise ValueError("Unexpected fields in the graph archive.")
            version = saved["version"]
            if (
                version.shape != ()
                or version.dtype != np.int64
                or version != _GRAPH_SCHEMA_VERSION
            ):
                raise ValueError("Unsupported development graph schema.")
            arrays = {key: saved[key] for key in _GRAPH_FIELDS}
        distances = arrays["edge_distance"]
        edge_count = distances.size
        expected = (
            (np.int64, rows.shape),
            (np.float64, (len(rows), 3)),
            (np.int64, (2, edge_count)),
            (np.float32, (edge_count,)),
            (np.float32, (edge_count, 1)),
            (np.float64, (edge_count,)),
        )
        for (name, values), (dtype, shape) in zip(
            arrays.items(), expected, strict=True
        ):
            if (
                values.shape != shape
                or values.dtype != dtype
                or not np.isfinite(values).all()
            ):
                raise ValueError(f"Invalid shape, dtype or values for {name}.")
        if not np.array_equal(arrays["original_node_indices"], rows):
            raise ValueError(
                "Saved development graph membership differs from the verified split."
            )
        if not np.array_equal(arrays["coordinates"], raw.coordinates[rows]):
            raise ValueError(
                "Saved development graph coordinates differ from the parent."
            )
        edges = arrays["edge_index"]
        if (edges < 0).any() or (edges >= len(rows)).any():
            raise ValueError("Saved development graph has out-of-bounds edges.")
    except (BadZipFile, EOFError, OSError, TypeError, ValueError) as exc:
        raise ValueError(
            f"Invalid development graph sidecar. Restore the matching output or retrain: {exc}"
        ) from exc

    graph = Data(
        **{key: torch.from_numpy(values) for key, values in arrays.items()},
        sample_ids=tuple(raw.sample_ids[index] for index in rows),
        dataset_sha256=raw.dataset_sha256,
        split_type="development",
        graph_protocol=protocol,
    )
    graph.split_sha256 = graph_split_digest(raw, graph)
    k = protocol["connectivity"].get("k_nearest")
    if k is not None:
        graph.effective_k = min(int(k), len(rows) - 1)
    return graph


def verify_development_graph(
    directory: Path,
    state: FittedPreprocessing,
    bundle: dict[str, str | int],
    raw: RawDataset,
    folds: list[tuple[Data, Data]],
    test: Data,
    calibration: Data,
    protocol: dict,
) -> None:
    """Verify the training population and exact graph used by the model bundle."""
    rows = development_rows(raw, folds, test, calibration)
    partition = TrainingPartition(raw.dataset_sha256, None, rows)
    if (
        state.dataset_sha256 != raw.dataset_sha256
        or state.partition_sha256 != partition.partition_sha256
        or bundle["training_observation_count"] != len(rows)
    ):
        raise ValueError(
            "Final model does not match the verified development pool. Retrain for this cycle."
        )
    if "development_graph_sha256" in bundle:
        payload = _read_development_graph(
            directory, str(bundle["development_graph_sha256"])
        )
        if (
            graph_digest(_saved_graph(payload, raw, rows, protocol))
            != bundle["training_graph_sha256"]
        ):
            raise ValueError(
                "Saved development graph binding differs from the model. Restore the matching output or retrain."
            )
    elif (
        build_development_graph(raw, folds, test, calibration, protocol).graph_sha256
        != bundle["training_graph_sha256"]
    ):
        raise ValueError(
            "Legacy model graph binding differs from the reconstructed development graph. "
            "Verify in the matching producer runtime or regenerate the results."
        )


def load_model_bundle(
    directory: Path,
    model: Module,
    feature_names: tuple[str, ...],
    class_names: tuple[str, ...],
    settings: dict,
) -> tuple[FittedPreprocessing, dict[str, str | int]]:
    """Verify the sidecar against the same checkpoint bytes loaded into the model."""
    state, digests, weights = read_model_bundle(
        directory, feature_names, class_names, settings["protocol"], settings=settings
    )
    model.load_state_dict(
        torch.load(BytesIO(weights), weights_only=True, map_location="cpu")
    )
    return state, digests


def write_calibration_binding(
    directory: Path,
    bundle: dict[str, str | int],
    dataset_sha256: str,
    split_sha256: str,
) -> None:
    """Record the model bundle, exact calibrator bytes and fitted split."""
    calibrator = (directory / "calibrator.pt").read_bytes()
    binding = {
        "version": 1,
        **bundle,
        "dataset_sha256": dataset_sha256,
        "calibration_split_sha256": split_sha256,
        "calibrator_sha256": hashlib.sha256(calibrator).hexdigest(),
    }
    (directory / CALIBRATION_BINDING).write_text(
        json.dumps(binding, indent=2) + "\n", encoding="utf-8"
    )


def verified_calibrator(
    directory: Path, bundle: dict[str, str | int], dataset_sha256: str
) -> BytesIO:
    """Verify a trusted local calibrator before returning its exact byte snapshot."""
    payload = _read_artifact(directory / CALIBRATION_BINDING, "Re-run evaluation.")
    try:
        binding = json.loads(payload)
    except ValueError as exc:
        raise ValueError("Malformed calibration binding. Re-run evaluation.") from exc
    expected_fields = {
        "version",
        *bundle,
        "dataset_sha256",
        "calibration_split_sha256",
        "calibrator_sha256",
    }
    if (
        not isinstance(binding, dict)
        or binding.keys() != expected_fields
        or type(binding.get("version")) is not int
        or binding["version"] != 1
        or binding.get("dataset_sha256") != dataset_sha256
        or any(binding.get(key) != value for key, value in bundle.items())
    ):
        raise ValueError(
            "Calibration binding does not match the model bundle. Re-run evaluation."
        )
    split = binding.get("calibration_split_sha256")
    if (
        not isinstance(split, str)
        or len(split) != 64
        or any(char not in "0123456789abcdef" for char in split)
    ):
        raise ValueError("Invalid calibration split provenance. Re-run evaluation.")
    calibrator = _read_artifact(directory / "calibrator.pt", "Re-run evaluation.")
    if binding.get("calibrator_sha256") != hashlib.sha256(calibrator).hexdigest():
        raise ValueError("Calibrator digest mismatch. Re-run evaluation.")
    return BytesIO(calibrator)
