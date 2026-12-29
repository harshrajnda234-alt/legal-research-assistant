from pathlib import Path

import pytest

from app.settings import load_settings

ROOT = Path(__file__).resolve().parent.parent
BASE_SETTINGS = (ROOT / "settings.yaml").read_text(encoding="utf-8")


def test_nonzero_temperature_is_rejected(tmp_path: Path) -> None:
    settings_path = tmp_path / "settings.yaml"
    settings_path.write_text(
        BASE_SETTINGS.replace("temperature: 0", "temperature: 0.5"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="temperature must be 0"):
        load_settings(settings_path)


def test_api_key_environment_variable_is_expanded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings_path = tmp_path / "settings.yaml"
    settings_path.write_text(
        BASE_SETTINGS.replace("api_key: ollama", "api_key: ${TEST_LLM_KEY}"),
        encoding="utf-8",
    )
    monkeypatch.setenv("TEST_LLM_KEY", "secret-value")
    settings = load_settings(settings_path)
    assert settings.llm.api_key == "secret-value"
