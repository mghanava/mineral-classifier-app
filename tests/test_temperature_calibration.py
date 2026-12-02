"""Verify temperature validity across production calibration boundaries."""

from io import BytesIO
from pathlib import Path

import pytest
import torch

from src.utilities.calibration_utils import CalibratedModel, TemperatureScaling

CPU = torch.device("cpu")
INVALID = (0.0, -1.0, float("inf"), float("nan"))


@pytest.fixture
def logits() -> torch.Tensor:
    """Return the fixed multiclass SC6.2 logits."""
    return torch.tensor(
        [[2, 1, -1], [0, 0, 0], [1, 1, -2], [-3, 0, 4]], dtype=torch.float32
    )


def _injected(temperature: float) -> CalibratedModel:
    model = CalibratedModel(method="temperature", device=CPU)
    model.model = TemperatureScaling(CPU, temperature).eval()
    model.classes = torch.arange(3)
    model.n_classes = 3
    model.use_binary_calibration = False
    model.calibrated = True
    return model


def _legacy(temperature: torch.Tensor) -> BytesIO:
    # Construct trusted fixture bytes using the existing schema, without the new saver.
    stream = BytesIO()
    torch.save(
        {
            "method": "temperature",
            "use_binary_calibration": False,
            "classes": torch.arange(3),
            "n_classes": 3,
            "eps": 1e-8,
            "calibrated": True,
            "model_state": {
                "model_class": "TemperatureScaling",
                "state_dict": {"T": temperature},
            },
            "iso_calibrators": None,
        },
        stream,
    )
    stream.seek(0)
    return stream


@pytest.mark.parametrize("temperature", [1.0, 0.5, 2.0])
def test_valid_temperature_output_and_reload(
    temperature: float, logits: torch.Tensor, tmp_path: Path
) -> None:
    """Preserve reference probabilities, ties, and exact save/reload outputs."""
    model = _injected(temperature)
    predicted = model.predict_proba(logits)
    expected = (logits.double() / temperature).softmax(dim=1)
    torch.testing.assert_close(predicted.double(), expected, rtol=1e-6, atol=1e-7)
    assert predicted.argmax(dim=1).tolist() == [0, 0, 0, 2]
    assert predicted[1].unique().numel() == 1
    assert predicted[2, 0] == predicted[2, 1]
    model.save_calibrated_model(str(tmp_path))
    restored = CalibratedModel.load_calibrated_model(tmp_path / "calibrator.pt")
    torch.testing.assert_close(
        restored.predict_proba(logits), predicted, atol=0, rtol=0
    )


@pytest.mark.parametrize("temperature", INVALID)
def test_invalid_temperature_runtime_boundaries(
    temperature: float, logits: torch.Tensor, tmp_path: Path
) -> None:
    """Reject each invalid state at initialization, prediction, save and reload."""
    with pytest.raises(ValueError, match="Initializing temperature"):
        TemperatureScaling(CPU, temperature)

    model = _injected(1.0)
    with torch.no_grad():
        model.model.T.fill_(temperature)
    with pytest.raises(ValueError, match="Scaling logits"):
        model.predict_proba(logits)
    with pytest.raises(ValueError, match="Saving temperature calibrator"):
        model.save_calibrated_model(str(tmp_path))
    assert not (tmp_path / "calibrator.pt").exists()

    with pytest.raises(ValueError, match="Regenerate the calibrator"):
        CalibratedModel.load_calibrated_model(_legacy(torch.tensor(temperature)))


def test_legacy_scalar_format_and_cast_validation(logits: torch.Tensor) -> None:
    """Load valid legacy bytes and reject wrong shapes and invalid cast results."""
    restored = CalibratedModel.load_calibrated_model(_legacy(torch.tensor(2.0)))
    torch.testing.assert_close(
        restored.predict_proba(logits), (logits / 2).softmax(1), atol=0, rtol=0
    )
    for invalid in (
        torch.tensor([1.0]),
        torch.tensor(1e-100, dtype=torch.float64),
        torch.tensor(1e100, dtype=torch.float64),
    ):
        with pytest.raises(ValueError, match="Regenerate the calibrator"):
            CalibratedModel.load_calibrated_model(_legacy(invalid))


def test_invalid_update_fails_before_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stop immediately after Adam produces an invalid temperature."""
    adam_step = torch.optim.Adam.step

    def invalid_step(optimizer, *args, **kwargs):
        adam_step(optimizer, *args, **kwargs)
        with torch.no_grad():
            optimizer.param_groups[0]["params"][0].zero_()

    monkeypatch.setattr(torch.optim.Adam, "step", invalid_step)
    labels = torch.arange(24) % 3
    logits = torch.nn.functional.one_hot(labels, 3).float()
    model = CalibratedModel(method="temperature", n_epochs=1, device=CPU)
    with pytest.raises(ValueError, match="Updating temperature with Adam"):
        model.fit(logits, labels)
    assert not model.calibrated
