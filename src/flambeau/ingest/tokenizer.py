# SPDX-License-Identifier: Apache-2.0
"""Load tokenizer data from the package or an explicit local deployment path."""

import base64
import gzip
import hashlib
import os
from pathlib import Path

import tiktoken

# tiktoken_ext.openai_public.o200k_base, MIT (see tokenizer/LICENSE.txt).
# https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken
_SHA256 = "446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d"
_PATTERN = "|".join(
    [
        r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?""",
        r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?""",
        r"\p{N}{1,3}",
        r" ?[^\s\p{L}\p{N}]+[\r\n/]*",
        r"\s*[\r\n]+",
        r"\s+(?!\S)",
        r"\s+",
    ]
)


class _LocalTokenizer:
    def __init__(self, encoding):
        self.encoding = encoding

    def encode(self, text):
        if isinstance(self.encoding, tiktoken.Encoding):
            return self.encoding.encode_ordinary(text)
        return self.encoding.encode(text, add_special_tokens=False).ids

    def decode(self, tokens):
        return self.encoding.decode(tokens)


def load_tokenizer(path=None):
    source = Path(path) if path else Path(__file__).with_name("tokenizer_data")
    if source.is_dir():
        for name in ("tokenizer.json", "o200k_base.tiktoken", "o200k_base.tiktoken.gz"):
            if (source / name).is_file():
                source = source / name
                break
    if not source.is_file():
        raise ValueError(f"No local tokenizer at {source}")
    if source.suffix == ".json":
        try:
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise RuntimeError(
                "Local tokenizer.json requires the tokenizers package"
            ) from exc
        return _LocalTokenizer(Tokenizer.from_file(str(source)))

    model = os.getenv("TIKTOKEN_MODEL_NAME", "gpt-4o-mini")
    if tiktoken.encoding_name_for_model(model) != "o200k_base":
        raise ValueError(f"No bundled encoding for TIKTOKEN_MODEL_NAME={model!r}")
    raw = source.read_bytes()
    if source.suffix == ".gz":
        raw = gzip.decompress(raw)
    if hashlib.sha256(raw).hexdigest() != _SHA256:
        raise ValueError("Invalid o200k_base tokenizer checksum")
    ranks = {
        base64.b64decode(token): int(rank)
        for token, rank in (line.split() for line in raw.splitlines())
    }
    return _LocalTokenizer(
        tiktoken.Encoding(
            name="o200k_base",
            pat_str=_PATTERN,
            mergeable_ranks=ranks,
            special_tokens={"<|endoftext|>": 199999, "<|endofprompt|>": 200018},
        )
    )
