"""Extended settings tests: env expansion, validation, range checks, missing sections."""

from app.settings import load_settings

BASE = """app:
  database: data/library.db
  reports_dir: corpus/reports
  host: 127.0.0.1
  port: 8000

corpus:
  registry: corpus/documents.yaml

embeddings:
  model: BAAI/bge-small-en-v1.5
  batch_size: 32
  chunk_tokens: 400
  chars_per_token: 4

llm:
  base_url: http://127.0.0.1:11434/v1
  api_key: ollama
  model: qwen2.5:3b
  temperature: 0
  timeout_seconds: 420

retrieval:
  top_k: 5
  candidate_k: 30
  rrf_k: 60
  min_score: 0.75
  min_similarity: 0.70
"""


def test_load_settings_defaults(tmp_path) -> None:
    settings_path = tmp_path / "settings.yaml"
    settings_path.write_text(BASE, encoding="utf-8")
    settings = load_settings(settings_path)
    assert settings.llm.model == "qwen2.5:3b"
    assert settings.llm.temperature == 0.0
    assert settings.llm.api_key == "ollama"
    assert settings.retrieval.min_score == 0.75
    assert settings.retrieval.min_similarity == 0.70
    assert settings.retrieval.top_k == 5


def test_temperature_nonzero_is_rejected(tmp_path) -> None:
    settings_path = tmp_path / "settings.yaml"
    settings_path.write_text(BASE.replace("temperature: 0", "temperature: 0.5"), encoding="utf-8")
    try:
        load_settings(settings_path)
    except ValueError as error:
        assert "temperature must be 0" in str(error)
    else:
        raise AssertionError("nonzero temperature was accepted")


def test_temperature_written_as_int_zero_is_accepted(tmp_path) -> None:
    settings_path = tmp_path / "settings.yaml"
    settings_path.write_text(BASE.replace("temperature: 0", "temperature: 0"), encoding="utf-8")
    settings = load_settings(settings_path)
    assert settings.llm.temperature == 0.0


def test_env_var_expansion(tmp_path, monkeypatch) -> None:
    settings_path = tmp_path / "settings.yaml"
    settings_path.write_text(
        BASE.replace("api_key: ollama", "api_key: ${TEST_LLM_KEY}"), encoding="utf-8"
    )
    monkeypatch.setenv("TEST_LLM_KEY", "secret-key-value")
    settings = load_settings(settings_path)
    assert settings.llm.api_key == "secret-key-value"


def test_env_var_missing_raises(tmp_path, monkeypatch) -> None:
    settings_path = tmp_path / "settings.yaml"
    settings_path.write_text(
        BASE.replace("api_key: ollama", "api_key: ${MISSING_LLM_KEY}"), encoding="utf-8"
    )
    monkeypatch.delenv("MISSING_LLM_KEY", raising=False)
    try:
        load_settings(settings_path)
    except ValueError as error:
        assert "MISSING_LLM_KEY" in str(error)
    else:
        raise AssertionError("unset env var was accepted")


def test_min_score_out_of_range_high(tmp_path) -> None:
    settings_path = tmp_path / "settings.yaml"
    settings_path.write_text(BASE.replace("min_score: 0.75", "min_score: 1.5"), encoding="utf-8")
    try:
        load_settings(settings_path)
    except ValueError as error:
        assert "min_score" in str(error)
    else:
        raise AssertionError("min_score > 1 was accepted")


def test_min_similarity_out_of_range_low(tmp_path) -> None:
    settings_path = tmp_path / "settings.yaml"
    settings_path.write_text(BASE.replace("min_similarity: 0.70", "min_similarity: -0.1"), encoding="utf-8")
    try:
        load_settings(settings_path)
    except ValueError as error:
        assert "min_similarity" in str(error)
    else:
        raise AssertionError("min_similarity < 0 was accepted")


def test_boundary_values_accepted(tmp_path) -> None:
    for score in (0.0, 0.5, 1.0):
        settings_path = tmp_path / "settings.yaml"
        settings_path.write_text(
            BASE.replace("min_score: 0.75", f"min_score: {score}"), encoding="utf-8"
        )
        settings = load_settings(settings_path)
        assert settings.retrieval.min_score == score


def test_missing_llm_section(tmp_path) -> None:
    content = BASE.replace("\nllm:\n", "")
    settings_path = tmp_path / "settings.yaml"
    settings_path.write_text(content, encoding="utf-8")
    try:
        load_settings(settings_path)
    except ValueError as error:
        assert "llm" in str(error)
    else:
        raise AssertionError("missing llm section was accepted")


def test_missing_required_llm_key(tmp_path) -> None:
    content = BASE.replace("  model: qwen2.5:3b\n", "")
    settings_path = tmp_path / "settings.yaml"
    settings_path.write_text(content, encoding="utf-8")
    try:
        load_settings(settings_path)
    except ValueError as error:
        assert "model" in str(error)
    else:
        raise AssertionError("missing llm.model was accepted")


def test_nonexistent_settings_file(tmp_path) -> None:
    try:
        load_settings(tmp_path / "nonexistent.yaml")
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("nonexistent file was accepted")


def test_unknown_top_level_field_is_rejected(tmp_path) -> None:
    settings_path = tmp_path / "settings.yaml"
    settings_path.write_text(BASE + "mystery: true\n", encoding="utf-8")
    try:
        load_settings(settings_path)
    except ValueError as error:
        assert "unknown top-level field" in str(error)
    else:
        raise AssertionError("unknown top-level field was accepted")


def test_unknown_section_field_is_rejected(tmp_path) -> None:
    settings_path = tmp_path / "settings.yaml"
    settings_path.write_text(
        BASE.replace("  min_similarity: 0.70", "  min_similarity: 0.70\n  magic: 1"),
        encoding="utf-8",
    )
    try:
        load_settings(settings_path)
    except ValueError as error:
        assert "unknown field" in str(error) and "magic" in str(error)
    else:
        raise AssertionError("unknown section field was accepted")


def test_bad_model_url_is_rejected(tmp_path) -> None:
    settings_path = tmp_path / "settings.yaml"
    settings_path.write_text(
        BASE.replace("http://127.0.0.1:11434/v1", "127.0.0.1:11434"),
        encoding="utf-8",
    )
    try:
        load_settings(settings_path)
    except ValueError as error:
        assert "base_url" in str(error)
    else:
        raise AssertionError("bad model URL was accepted")


def test_top_k_larger_than_candidate_k_is_rejected(tmp_path) -> None:
    settings_path = tmp_path / "settings.yaml"
    settings_path.write_text(
        BASE.replace("top_k: 5", "top_k: 40"), encoding="utf-8"
    )
    try:
        load_settings(settings_path)
    except ValueError as error:
        assert "top_k" in str(error) and "candidate_k" in str(error)
    else:
        raise AssertionError("top_k > candidate_k was accepted")


def test_api_key_environment_name_is_recorded_without_the_value(
    tmp_path, monkeypatch
) -> None:
    settings_path = tmp_path / "settings.yaml"
    settings_path.write_text(
        BASE.replace("api_key: ollama", "api_key: ${DAY4_LLM_KEY}"),
        encoding="utf-8",
    )
    monkeypatch.setenv("DAY4_LLM_KEY", "super-secret-value")
    settings = load_settings(settings_path)
    assert settings.llm.api_key == "super-secret-value"
    assert settings.llm.api_key_env == "DAY4_LLM_KEY"
    assert "super-secret-value" not in repr(settings)
