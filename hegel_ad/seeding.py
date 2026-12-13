"""Reproducible independent random streams for paired simulation experiments."""

import hashlib
import json


def derive_seed(split: str, stream_id: int | str, episode_id: int | str,
                actor: str, channel: str) -> int:
    """Encode typed fields unambiguously, including strings with delimiters."""
    key = json.dumps((split, stream_id, episode_id, actor, channel),
                     ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    digest = hashlib.blake2b(key, digest_size=8, person=b"hegel-ad-seed-v2")
    return int.from_bytes(digest.digest(), "big")


def episode_seeds(split: str, stream_id: int | str, episode_id: int | str) -> tuple[int, int]:
    """Sensor and traffic tapes depend on the episode, never the comparator."""
    return (derive_seed(split, stream_id, episode_id, "ego", "sensor"),
            derive_seed(split, stream_id, episode_id, "traffic", "motion"))
