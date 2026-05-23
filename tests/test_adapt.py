import gc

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


@pytest.fixture()
def small_model_and_tokenizer(small_model_id: str):
    pytest.importorskip("mlx")
    pytest.importorskip("mlx_lm")

    from dserve.model.loader import load_full

    try:
        return load_full(small_model_id)
    except _model_fetch_errors() as exc:
        pytest.skip(f"could not load {small_model_id}: {exc}")


def test_shard_model_rank_0_keeps_embed_and_first_half(small_model_and_tokenizer) -> None:
    from dserve.model.adapt import shard_model

    model, tokenizer = small_model_and_tokenizer

    sharded = shard_model(model, tokenizer, rank=0, world_size=2, layer_range=(0, 12))

    assert sharded.embed is not None
    assert sharded.lm_head is None
    assert sharded.tied_lm_head is True
    assert len(sharded.layers) == 12
    assert all(layer is None for layer in model.model.layers[12:])


def test_shard_model_last_rank_keeps_norm_lm_head_and_second_half(
    small_model_and_tokenizer,
) -> None:
    from dserve.model.adapt import shard_model

    model, tokenizer = small_model_and_tokenizer

    sharded = shard_model(model, tokenizer, rank=1, world_size=2, layer_range=(12, 24))

    if sharded.tied_lm_head:
        assert sharded.embed is not None
        assert sharded.lm_head is None
    else:
        assert sharded.embed is None
        assert sharded.lm_head is not None

    assert sharded.tied_lm_head is True
    assert sharded.norm is not None
    assert len(sharded.layers) == 12
    assert all(layer is None for layer in model.model.layers[:12])


def test_shard_model_tied_embedding_detection(small_model_and_tokenizer) -> None:
    from dserve.model.adapt import shard_model

    model, tokenizer = small_model_and_tokenizer

    sharded = shard_model(model, tokenizer, rank=1, world_size=2, layer_range=(12, 24))

    assert sharded.tied_lm_head is True
    assert sharded.embed is not None
    assert sharded.lm_head is None


def test_shard_model_releases_unowned_layer_memory_best_effort(
    small_model_and_tokenizer,
) -> None:
    import mlx.core as mx

    from dserve.model.adapt import shard_model

    if not hasattr(mx, "metal") or not hasattr(mx.metal, "get_active_memory"):
        pytest.skip("mx.metal.get_active_memory is unavailable")

    model, tokenizer = small_model_and_tokenizer
    before = mx.metal.get_active_memory()

    sharded = shard_model(model, tokenizer, rank=0, world_size=2, layer_range=(0, 12))
    del model
    gc.collect()
    mx.metal.clear_cache()

    after = mx.metal.get_active_memory()
    assert sharded.layers
    assert after < before


def test_sharded_embed_roundtrips_single_token(small_model_and_tokenizer) -> None:
    import mlx.core as mx

    from dserve.model.adapt import shard_model

    model, tokenizer = small_model_and_tokenizer
    sharded = shard_model(model, tokenizer, rank=0, world_size=2, layer_range=(0, 12))

    assert sharded.embed is not None
    output = sharded.embed(mx.array([[0]]))

    assert output.shape == (1, 1, sharded.config.hidden_size)
