"""Shared pytest fixtures. Each plan adds its own as needed."""

import pytest


@pytest.fixture(scope="session")
def small_model_id() -> str:
    return "mlx-community/Qwen2.5-0.5B-Instruct-4bit"
