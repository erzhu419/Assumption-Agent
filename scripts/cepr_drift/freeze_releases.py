"""Freeze once or independently re-execute every offline release and verify the lock."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from cepr_drift.family_registry import FrozenFamilyRegistry
from cepr_drift.release_registry import LOCK_PATH, discover_releases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="read-only replay against the committed manifest")
    args = parser.parse_args()
    if args.verify or LOCK_PATH.exists():
        registry = FrozenFamilyRegistry.load(LOCK_PATH)
        if registry != discover_releases():
            raise SystemExit("Release replay differs from the lock. No families replaced.")
    else:
        registry = discover_releases()
        registry.save(LOCK_PATH)
    rejected = [c for c in registry.candidates if not c.eligible]
    eligible = len(registry.candidates) - len(rejected)
    print(f"candidates={len(registry.candidates)} eligible={eligible} rejected={len(rejected)} "
          f"merged={eligible - len(registry.components)} independent={len(registry.components)}")
    print(f"development={len(registry.development)} controlled={len(registry.controlled)} "
          f"conditional_canary={len(registry.conditional_canary)} reserve={len(registry.reserve)} "
          f"sufficient_support={registry.sufficient_support}")
    print(f"registry_commitment={registry.registry_commitment}")


if __name__ == "__main__":
    main()
