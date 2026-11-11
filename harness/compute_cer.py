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
