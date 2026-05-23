import pytest

pytestmark = pytest.mark.integration


def _model_fetch_errors() -> tuple[type[BaseException], ...]:
    errors: list[type[BaseException]] = [ConnectionError, OSError, TimeoutError]

    try:
        from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError
    except ImportError:
        pass
    else:
        errors.extend([HfHubHTTPError, LocalEntryNotFoundError])

    try:
        import requests
    except ImportError:
        pass
    else:
        errors.append(requests.exceptions.RequestException)

    return tuple(errors)


@pytest.fixture(scope="session")
def small_model_and_tokenizer(small_model_id: str):
    pytest.importorskip("mlx")
    pytest.importorskip("mlx_lm")

    from dserve.model.loader import load_full

    try:
        return load_full(small_model_id)
    except _model_fetch_errors() as exc:
        pytest.skip(f"could not load {small_model_id}: {exc}")


def test_load_full_returns_model_and_tokenizer(small_model_and_tokenizer) -> None:
    import mlx.nn as nn
    from mlx_lm.tokenizer_utils import TokenizerWrapper

    model, tokenizer = small_model_and_tokenizer

    assert isinstance(model, nn.Module)
    assert isinstance(tokenizer, TokenizerWrapper)


def test_count_layers_returns_qwen_layer_count(small_model_and_tokenizer) -> None:
    from dserve.model.loader import count_layers

    model, _ = small_model_and_tokenizer

    assert count_layers(model) == 24


def test_count_layers_rejects_non_llm_module() -> None:
    pytest.importorskip("mlx")
    pytest.importorskip("mlx_lm")

    import mlx.nn as nn

    from dserve.model.loader import count_layers

    module = nn.Linear(1, 1)

    with pytest.raises(NotImplementedError, match="model.model.layers"):
        count_layers(module)
