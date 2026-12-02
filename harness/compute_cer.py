"""CER metric -- owner: Rob.

Agreed normalization: collapse any whitespace run to a single space and strip the ends;
case and punctuation are preserved.
"""
import re

import jiwer


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def compute_cer(reference: str, hypothesis: str) -> float:
    """Character error rate = (S + D + I) / N on the reference."""
    return jiwer.cer(normalize(reference), normalize(hypothesis))


BLOCK_NAMES = ("title", "pt10", "pt12", "pt16")


def block_cers(reference: str, hypothesis: str) -> dict[str, float]:
    """CER per printed block (title, 10 pt, 12 pt, 16 pt) from one alignment of the full page.

    Ground-truth blocks are separated by blank lines. The OCR output is aligned once to the
    whole normalized reference (Levenshtein edit operations); each substitution or deletion is
    charged to the block of the reference character it hits, and each insertion to the block
    only when it falls between two characters of that block. Insertions between blocks or
    outside the page text (border junk) are charged to no block but still count in compute_cer.
    """
    from rapidfuzz.distance import Levenshtein

    blocks = [normalize(b) for b in reference.split("\n\n") if b.strip()]
    if len(blocks) != len(BLOCK_NAMES):
        raise ValueError(f"expected {len(BLOCK_NAMES)} blocks, found {len(blocks)}")
    ref = " ".join(blocks)
    owner = []  # block index per reference character; -1 for the joining spaces
    for i, b in enumerate(blocks):
        owner.extend([i] * len(b))
        if i < len(blocks) - 1:
            owner.append(-1)
    errors = [0] * len(blocks)
    for op in Levenshtein.editops(ref, normalize(hypothesis)):
        p = op.src_pos
        if op.tag in ("replace", "delete"):
            if owner[p] >= 0:
                errors[owner[p]] += 1
        elif 0 < p < len(ref) and owner[p - 1] == owner[p] >= 0:
            errors[owner[p]] += 1
    return {name: errors[i] / len(blocks[i]) for i, name in enumerate(BLOCK_NAMES)}
