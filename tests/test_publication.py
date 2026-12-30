# SPDX-License-Identifier: Apache-2.0
"""Ingestion limits and provider validation without a database."""

import math

import pytest

from flambeau import FlambeauConfig, FlambeauRuntime
from flambeau.ingest.chunking import build_chunks
from flambeau.ingest.errors import ProviderError
from flambeau.ingest.tokenizer import load_tokenizer


@pytest.fixture(scope="module")
def tokenizer():
    return load_tokenizer()


@pytest.mark.parametrize("custom", [True, False])
async def test_hard_embedding_cap_for_default_and_custom_chunkers(tokenizer, custom):
    runtime = FlambeauRuntime(FlambeauConfig(max_embed_tokens=128), tokenizer=tokenizer)
    text = " ".join(["word"] * 300)
    if custom:
        runtime.chunking_func = lambda *_: [{"content": text, "chunk_order_index": 0}]

    chunks, _ = await build_chunks(runtime, "doc", "test.md", {"content": text})
    assert len(chunks) > 1
    assert all(
        0 < len(tokenizer.encode(c["content"])) == c["tokens"] <= 128
        for c in chunks.values()
    )
    if not custom:
        # Exactly one final partial window, no short duplicate tail.
        assert len(chunks) == 1 + math.ceil((300 - 128) / (128 - 100))


async def test_embedding_batches_keep_order_and_validate_input_first(tokenizer):
    batches = []

    async def embed(texts):
        batches.append(len(texts))
        return [[float(t), 1] for t in texts]

    runtime = FlambeauRuntime(
        FlambeauConfig(embedding_dim=2, embedding_batch_num=10, max_embed_tokens=128),
        embed=embed,
        tokenizer=tokenizer,
    )
    values = [str(i) for i in range(25)]
    vectors = await runtime.embed_texts(values)
    assert [row[0] for row in vectors] == list(range(25))
    assert await runtime.embed_texts([]) == []
    with pytest.raises(ValueError, match="MAX_EMBED_TOKENS"):
        await runtime.embed_texts([*values, " word" * 129])
    assert batches == [10, 10, 5]


@pytest.mark.parametrize(
    "vectors",
    [[], [[0, 1], [1, 0]], [[0, 1, 2]], [[1, float("nan")]], [[float("inf"), 1]]],
)
async def test_bad_provider_vectors_never_reach_storage(tokenizer, vectors):
    async def embed(_texts):
        return vectors

    runtime = FlambeauRuntime(
        FlambeauConfig(embedding_dim=2), embed=embed, tokenizer=tokenizer
    )
    with pytest.raises(ProviderError):
        await runtime.embed_texts(["word"])


async def test_invalid_input_never_reaches_a_provider_or_bolt(tokenizer):
    runtime = FlambeauRuntime(tokenizer=tokenizer)
    with pytest.raises(ValueError):
        await runtime.ingest_text(" \t")
    with pytest.raises(ValueError):
        await runtime.ingest_text("content", allocation="invalid")


@pytest.mark.parametrize("decision", [None, "", "reject", True])
async def test_unknown_admission_result_stops_before_storage_and_models(
    decision, tokenizer, monkeypatch
):
    from flambeau.lifecycle import jobs

    class InvalidPolicy:
        async def evaluate(self, doc_id, file_path, metadata, text):
            return decision

    async def forbidden(*args, **kwargs):
        pytest.fail("A failed policy allowed data to leave the runtime")

    monkeypatch.setattr(jobs, "publish_inline", forbidden)
    runtime = FlambeauRuntime(embed=forbidden, llm=forbidden, tokenizer=tokenizer)
    runtime.plugins.register(InvalidPolicy())
    with pytest.raises(RuntimeError, match="admission policy"):
        await runtime.ingest_text("private text", allocation="now")


async def test_model_stream_failure_is_reported_as_provider_error(tokenizer):
    async def provider(*args, **kwargs):
        async def stream():
            yield "partial"
            raise OSError("private diagnostic")

        return stream()

    runtime = FlambeauRuntime(llm=provider, tokenizer=tokenizer)
    response = await runtime.complete("hello", stream=True)
    with pytest.raises(ProviderError, match="Chat stream") as error:
        _ = [token async for token in response]
    assert "private diagnostic" not in str(error.value)


async def test_openai_response_order_and_streaming(tokenizer):
    import json

    import httpx
    import openai

    duplicate = False

    def respond(request):
        if request.url.path.endswith("/embeddings"):
            return httpx.Response(
                200,
                json={
                    "object": "list",
                    "model": "local",
                    "data": [
                        {"object": "embedding", "index": 1, "embedding": [0.0, 1.0]},
                        {
                            "object": "embedding",
                            "index": int(duplicate),
                            "embedding": [1.0, 0.0],
                        },
                    ],
                    "usage": {"prompt_tokens": 2, "total_tokens": 2},
                },
            )
        assert json.loads(request.content)["stream"] is True
        payload = {
            "id": "test",
            "model": "local",
            "object": "chat.completion.chunk",
            "created": 0,
            "choices": [{"index": 0, "delta": {"content": "text"}}],
        }
        return httpx.Response(
            200,
            text=f"data: {json.dumps(payload)}\n\ndata: [DONE]\n\n",
            headers={"content-type": "text/event-stream"},
        )

    rt = FlambeauRuntime(FlambeauConfig(embedding_dim=2), tokenizer=tokenizer)
    async with openai.AsyncOpenAI(
        api_key="local",
        base_url="https://local.invalid/v1",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
    ) as sdk:
        rt._clients.update(query=sdk, embedding=sdk)
        assert await rt.embed_texts(["A", "B"]) == [[1, 0], [0, 1]]
        duplicate = True
        with pytest.raises(ProviderError, match="indices"):
            await rt.embed_texts(["A", "B"])
        chunks = await rt.complete("hello", stream=True)
        assert [chunk async for chunk in chunks] == ["text"]
