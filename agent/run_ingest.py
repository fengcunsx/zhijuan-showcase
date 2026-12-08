"""Run MemoryAgent extraction over a configurable chapter prefix.

Example:
    python agent/run_ingest.py --chapters 10
    python agent/run_ingest.py --chapters 10 --raw-text-k 5 --entity-log-k 15
    python agent/run_ingest.py --chapters 10 --cure
"""

import argparse
import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent.ingest import ingest
from agent.memory_agent import (
    DEFAULT_ENTITY_LOG_K,
    DEFAULT_PINNED_TOKEN_CAP,
    DEFAULT_RAW_TEXT_K,
)
from graphMemory.memory_system import MemorySystem


TXT_DIR = r"E:\agent\novelWorkspace\story\tcjbf\txt"
REPORT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reports")


def load_chapters(count):
    """
    Load the numbered chapter files used by the extraction runner.

    Args:
        count: Number of consecutive chapter files to read from ``TXT_DIR``; the loop opens ``1.txt`` through ``{count}.txt`` as UTF-8.

    Returns:
        A list of ``(chapter_id, text)`` pairs in ascending order. Chapter ``12`` is returned as ``("ch.12", contents_of_12_txt)``; the list is empty when ``count`` is zero or negative.

    Raises:
        FileNotFoundError: A numbered chapter file in the requested prefix is absent.
        UnicodeDecodeError: A chapter file is not valid UTF-8.

    Example:
        ``load_chapters(2)`` reads ``1.txt`` and ``2.txt`` under ``TXT_DIR`` and returns ``[("ch.1", text_from_1_txt), ("ch.2", text_from_2_txt)]``.
    """
    chapters = []
    for number in range(1, count + 1):
        path = os.path.join(TXT_DIR, f"{number}.txt")
        with open(path, encoding="utf-8") as source:
            chapters.append((f"ch.{number}", source.read()))
    return chapters


def parse_args():
    """
    Parse the extraction runner's command-line options.

    Returns:
        An ``argparse.Namespace`` with ``chapters``, ``raw_text_k``, ``entity_log_k``, ``pinned_token_cap``, and ``cure`` fields. Defaults come from the MemoryAgent context constants; ``cure`` is false unless its flag is present.

    Example:
        Running ``python agent/run_ingest.py --chapters 12 --raw-text-k 5 --entity-log-k 15 --cure`` produces namespace values ``chapters=12``, ``raw_text_k=5``, ``entity_log_k=15``, and ``cure=True``.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--chapters", type=int, default=10)
    parser.add_argument("--raw-text-k", type=int, default=DEFAULT_RAW_TEXT_K)
    parser.add_argument("--entity-log-k", type=int, default=DEFAULT_ENTITY_LOG_K)
    parser.add_argument(
        "--pinned-token-cap",
        type=int,
        default=DEFAULT_PINNED_TOKEN_CAP,
    )
    parser.add_argument("--cure", action="store_true")
    return parser.parse_args()


async def main():
    """
    Run MemoryAgent extraction for the chapter prefix selected by the CLI.

    The command reads the selected UTF-8 chapter files, prints their total character
    count, creates a ``MemorySystem``, and passes the chapters and memory-window
    options to ``agent.ingest.ingest``.

    Returns:
    ``None`` after the ingest report has been written and its summary printed. Exceptions from chapter loading or ingestion propagate to the CLI caller.

    Example:
    ``python agent/run_ingest.py --chapters 12 --raw-text-k 5 --entity-log-k 15`` processes ``1.txt`` through ``12.txt`` and writes the resulting ingest report under ``agent/reports``.
    """
    args = parse_args()
    chapters = load_chapters(args.chapters)
    total_chars = sum(len(text) for _, text in chapters)
    print(
        "=== ingest "
        f"raw_text_k={args.raw_text_k} entity_log_k={args.entity_log_k} "
        f"N={args.chapters} cure={args.cure} ({total_chars} chars total) ==="
    )

    os.makedirs(REPORT_DIR, exist_ok=True)
    suffix = "_cure" if args.cure else ""
    report_name = (
        f"ingest_R{args.raw_text_k}_E{args.entity_log_k}_N{args.chapters}{suffix}.json"
    )
    out_path = os.path.join(REPORT_DIR, report_name)

    memory = MemorySystem()
    try:
        await ingest(
            memory,
            chapters,
            novel_id="tcjbf-eval",
            raw_text_k=args.raw_text_k,
            entity_log_k=args.entity_log_k,
            pinned_token_cap=args.pinned_token_cap,
            cure=args.cure,
            wipe=True,
            out_path=out_path,
            verbose=False,
        )
    finally:
        memory.close()


if __name__ == "__main__":
    asyncio.run(main())
