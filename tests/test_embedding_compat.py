# SPDX-License-Identifier: Apache-2.0
"""Embedding dimension selection and OpenAI-compatible provider behavior."""

from __future__ import annotations

import json
from dataclasses import replace

import httpx
import openai
import pytest

from flambeau import FlambeauConfig, FlambeauRuntime
from flambeau.config import requested_embedding_dim
from flambeau.ingest.errors import ProviderError


def test_default_and_explicit_widths_remain_distinct(monkeypatch):
    monkeypatch.delenv("EMBEDDING_DIM", raising=False)
    default = FlambeauConfig.from_env()
    assert default.embedding_dim == FlambeauConfig().embedding_dim == 1536
    assert requested_embedding_dim(default.embedding_dim) is None
    assert (
        requested_embedding_dim(replace(default, workspace="copy").embedding_dim)
        is None
    )

    monkeypatch.setenv("EMBEDDING_DIM", "1536")
    assert requested_embedding_dim(FlambeauConfig.from_env().embedding_dim) == 1536
    assert (
        requested_embedding_dim(FlambeauConfig(embedding_dim=1536).embedding_dim)
        == 1536
    )
    for invalid in [True, 0, -1, 2.5, None]:
        with pytest.raises(ValueError, match="EMBEDDING_DIM"):
            FlambeauConfig(embedding_dim=invalid)
    for invalid in ["", "0", "negative"]:
        monkeypatch.setenv("EMBEDDING_DIM", invalid)
        with pytest.raises(ValueError):
            FlambeauConfig.from_env()


@pytest.mark.parametrize(
    "endpoint,model,send_dim",
    [
        ("https://api.openai.com/v1", "text-embedding-3-small", True),
        ("https://api.openai.com/v1/", "text-embedding-3-large", True),
        ("https://api.openai.com/v1", "custom", False),
        ("https://local.invalid/v1", "custom", False),
        ("https://local.invalid/v1", "text-embedding-3-small", False),
    ],
)
async def test_embedding_request_respects_provider(endpoint, model, send_dim):
    sent = []

    def respond(request):
        sent.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "object": "list",
                "model": model,
                "data": [
                    {"object": "embedding", "index": 0, "embedding": [1.0] * 1024}
                ],
                "usage": {"prompt_tokens": 1, "total_tokens": 1},
            },
        )

    rt = FlambeauRuntime(FlambeauConfig(embedding_model=model, embedding_dim=1024))
    async with openai.AsyncOpenAI(
        api_key="fixture",
        base_url=endpoint,
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
    ) as sdk:
        rt._clients["embedding"] = sdk
        assert len((await rt.embed_texts(["Example"]))[0]) == 1024
    assert len(sent) == 1 and sent[0]["model"] == model
    if send_dim:
        assert sent[0]["dimensions"] == 1024
    else:
        assert "dimensions" not in sent[0]


async def test_custom_embedder_is_never_resized():
    async def wrong_width(texts):
        return [[1.0] * 1536 for _ in texts]

    rt = FlambeauRuntime(FlambeauConfig(embedding_dim=1024), embed=wrong_width)
    with pytest.raises(ProviderError, match="dimension 1024.*1536"):
        await rt.embed_texts(["Example"])
