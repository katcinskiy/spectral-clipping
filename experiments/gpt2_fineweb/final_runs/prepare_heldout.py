"""Write the held-out validation set of the GPT-2 runs: 15,036 blocks of 1,024 GPT-2 tokens.

The text is the start of one FineWeb shard that lies outside the training data. The training
set of `prepare_dataset.py` is the first 2B tokens of the `sample-10BT` stream. The stream reads
its shards in sorted order, and 2B tokens end before shard `014_00000`.

Whole documents are tokenized in file order. An EOS token is appended to each document, and the
token stream is cut into blocks of 1,024 tokens, as in `prepare_dataset.py`.

Download the shard first (revision 9bb295ddab0e05d785b879661af7260fed5140fc of
HuggingFaceFW/fineweb, file sample/10BT/014_00000.parquet), then run

    python experiments/gpt2_fineweb/final_runs/prepare_heldout.py \
        --parquet PATH/014_00000.parquet --output-dir HELDOUT_DIR
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np


FINEWEB_REVISION = "9bb295ddab0e05d785b879661af7260fed5140fc"
HELDOUT_SHARD = "sample/10BT/014_00000.parquet"
PARQUET_SHA256 = (
    "7168f92a680b3e28155a6b654ebf235b19bf4d2ab35f91dbab3fb47cbd629a8e"
)
# SHA-256 of the token file that was used for the paper runs.
TOKEN_SHA256 = "cf1f74aec403285c0612b9a908feda1fa64f0bf84ee8979afd913dc5fb839a02"

VOCAB_SIZE = 50_257
EOS_TOKEN_ID = 50_256
BLOCK_SIZE = 1_024
HELDOUT_BLOCKS = 15_036


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pack_heldout(parquet_path: Path, output_dir: Path, tokenizer_name: str) -> Path:
    """Tokenize whole documents and write fixed-size held-out blocks."""
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    if sha256(parquet_path) != PARQUET_SHA256:
        raise ValueError(f"SHA-256 mismatch for {parquet_path}")

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, use_fast=True)
    if tokenizer.eos_token_id != EOS_TOKEN_ID or len(tokenizer) != VOCAB_SIZE:
        raise ValueError("tokenizer is not the expected GPT-2 tokenizer")

    token_path = output_dir / "heldout_tokens.uint16"
    token_tmp = token_path.with_suffix(token_path.suffix + ".tmp")

    pending_tokens: list[int] = []
    written_tokens = 0
    documents_read = 0
    max_blocks = HELDOUT_BLOCKS

    parquet = pq.ParquetFile(parquet_path)
    stop = False
    with token_tmp.open("wb") as token_handle:
        for record_batch in parquet.iter_batches(batch_size=256, columns=["text"]):
            texts = record_batch.column("text").to_pylist()
            encoded = tokenizer(
                texts,
                add_special_tokens=False,
                padding=False,
                truncation=False,
            )["input_ids"]

            for text, token_ids in zip(texts, encoded):
                if not text:
                    continue
                token_ids.append(EOS_TOKEN_ID)
                documents_read += 1

                pending_tokens.extend(token_ids)

                available_blocks = len(pending_tokens) // BLOCK_SIZE
                remaining_blocks = max_blocks - written_tokens // BLOCK_SIZE
                flush_blocks = min(available_blocks, remaining_blocks)
                flush_tokens = flush_blocks * BLOCK_SIZE
                if flush_tokens:
                    token_array = np.asarray(
                        pending_tokens[:flush_tokens], dtype=np.uint16
                    )
                    token_array.tofile(token_handle)
                    written_tokens += flush_tokens
                    del pending_tokens[:flush_tokens]

                if written_tokens >= max_blocks * BLOCK_SIZE:
                    stop = True
                    break

            if stop:
                break
            if documents_read % 10_000 < 256:
                print(f"[heldout] documents={documents_read:,}, tokens={written_tokens:,}")

    if written_tokens < max_blocks * BLOCK_SIZE:
        token_tmp.unlink(missing_ok=True)
        raise RuntimeError(
            f"held-out shard exhausted before {max_blocks:,} blocks: tokens={written_tokens:,}"
        )

    token_tmp.replace(token_path)
    print(f"[heldout] wrote {written_tokens:,} tokens ({max_blocks:,} blocks) from "
          f"{documents_read:,} documents to {token_path}")
    return token_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--parquet", type=Path, required=True,
                        help=f"Local copy of {HELDOUT_SHARD} at revision {FINEWEB_REVISION}")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tokenizer-name", default="gpt2")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    token_path = pack_heldout(args.parquet, args.output_dir, args.tokenizer_name)
    actual = sha256(token_path)
    if actual != TOKEN_SHA256:
        raise RuntimeError(
            f"{token_path} has SHA-256 {actual}. The paper runs used a file with SHA-256 {TOKEN_SHA256}."
        )
    print("[heldout] SHA-256 matches the validation set of the paper runs")


if __name__ == "__main__":
    main()
