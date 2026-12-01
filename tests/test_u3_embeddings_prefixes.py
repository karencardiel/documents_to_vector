"""E5 is asymmetric: the role prefixes must be exactly as documented in each configuration."""
import pytest

from app.u3_embeddings import ALL_MODELS, EVAL_ONLY_MODELS, MODEL_CONFIG, PRODUCTION_MODELS, prefix_for, prepare_texts


def test_e5_correct_prefixes():
    assert prefix_for("e5_correct", "document") == "passage: "
    assert prefix_for("e5_correct", "query") == "query: "


def test_e5_no_prefix_has_no_prefix_on_either_side():
    assert prefix_for("e5_no_prefix", "document") == ""
    assert prefix_for("e5_no_prefix", "query") == ""


def test_e5_swapped_is_the_opposite_of_correct():
    assert prefix_for("e5_swapped", "document") == prefix_for("e5_correct", "query")
    assert prefix_for("e5_swapped", "query") == prefix_for("e5_correct", "document")


@pytest.mark.parametrize("key", ["own_simcse", "multilingual_minilm"])
def test_symmetric_models_never_get_prefixes(key):
    assert prepare_texts(["hola"], key, "document") == ["hola"]
    assert prepare_texts(["hola"], key, "query") == ["hola"]


def test_prepare_texts_applies_prefix():
    assert prepare_texts(["a", "b"], "e5_correct", "document") == ["passage: a", "passage: b"]


def test_invalid_side_rejected():
    with pytest.raises(ValueError):
        prefix_for("e5_correct", "passage")


def test_configuration_catalogue():
    assert PRODUCTION_MODELS == ["own_simcse", "multilingual_minilm", "e5_correct"]
    assert set(EVAL_ONLY_MODELS) == {"e5_no_prefix", "e5_swapped"}
    assert MODEL_CONFIG["own_simcse"]["model_id"] == "Perry-DLC/upy-u2t02-simcse"
    assert {k: MODEL_CONFIG[k]["dimension"] for k in ALL_MODELS} == {
        "own_simcse": 768, "multilingual_minilm": 384, "e5_correct": 768, "e5_no_prefix": 768, "e5_swapped": 768,
    }
