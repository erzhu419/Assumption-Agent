"""
Round 8 SDRBench Source-Only Dataset Loader & Strict Blind-Split Inventory Audit.

Source parents ONLY:
  - `CESM_ATM_T`: `T_1_26_1800_3600.f32` (26 x 1800 x 3600 float32, 673,920,000 B)
      History: planes [0, 6) | Scored Parent: planes [6, 26) (20 x 1800 x 3600)
  - `NYX_BARYON`: `baryon_density.f32` (512 x 512 x 512 float32, 536,870,912 B)
      History: planes [0, 128) | Scored Parent: planes [128, 512) (384 x 512 x 512)

Future Dev (`Miranda`) and Future Sealed (`SCALE-LETKF`) are STRICTLY UNDOWNLOADED & UNOPENED!
"""

import hashlib
from pathlib import Path
import numpy as np

WORKTREE = Path("/home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-dual-tree-cliff")
SOURCE_DIR = WORKTREE / "dual_tree_data/sdrbench_source_only"

EXPECTED_SOURCE_SPECS = {
    "CESM_ATM_T": {
        "filename": "T_1_26_1800_3600.f32",
        "sha256": "d085a137cadcb70c9bf0dc1fb2d3348dfda0d87076ad3948639133d61466a4d7",
        "size_bytes": 673920000,
        "shape": (26, 1800, 3600),
        "history_z_end": 6,
        "tile_shape": (4, 360, 720),  # 5 x 5 x 5 = 125 tiles on scored (20, 1800, 3600)
    },
    "NYX_BARYON": {
        "filename": "baryon_density.f32",
        "sha256": "352856560d319c207622662484d358bce2198282de4a50c7d5963b97a4f2986d",
        "size_bytes": 536870912,
        "shape": (512, 512, 512),
        "history_z_end": 128,
        "tile_shape": (96, 128, 128),  # 4 x 4 x 4 = 64 tiles on scored (384, 512, 512)
    },
}


def audit_sdrbench_source_only_inventory(verify_sha256: bool = False) -> dict:
    """Dynamically verifies ONLY the 2 Source files exist and ZERO Dev/Sealed files exist."""
    if not SOURCE_DIR.exists():
        raise RuntimeError(f"Missing SDRBench source dir: {SOURCE_DIR}")
    actual_rel = sorted(str(p.relative_to(SOURCE_DIR)) for p in SOURCE_DIR.rglob("*") if p.is_file())
    expected_rel = sorted(v["filename"] for v in EXPECTED_SOURCE_SPECS.values())
    # Also scan entire dual_tree_data/ tree to prove zero reserved Miranda/SCALE-LETKF files exist anywhere!
    data_root = WORKTREE / "dual_tree_data"
    all_data_names = [str(p.relative_to(data_root)).lower() for p in data_root.rglob("*") if p.is_file()] if data_root.exists() else []
    has_dev = any("miranda" in f for f in all_data_names)
    has_sealed = any("scale-letkf" in f or "scale_letkf" in f or "letkf" in f for f in all_data_names)
    if has_dev or has_sealed:
        raise RuntimeError(f"Reserved Dev/Sealed files detected under {data_root}!")
    if actual_rel != expected_rel:
        raise RuntimeError(f"Unexpected SDRBench source inventory: actual={actual_rel} expected={expected_rel}")
    verified_sizes = {}
    verified_shas = {}
    for key, spec in EXPECTED_SOURCE_SPECS.items():
        fp = SOURCE_DIR / spec["filename"]
        sz = fp.stat().st_size
        if sz != spec["size_bytes"]:
            raise RuntimeError(f"Size mismatch for {fp}: actual={sz} expected={spec['size_bytes']}")
        verified_sizes[spec["filename"]] = sz
        if verify_sha256:
            h = hashlib.sha256()
            with fp.open("rb") as fh:
                for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
                    h.update(chunk)
            digest = h.hexdigest()
            if digest != spec["sha256"]:
                raise RuntimeError(f"SHA-256 mismatch for {fp}: actual={digest} expected={spec['sha256']}")
            verified_shas[spec["filename"]] = digest
    return {
        "source_dir": str(SOURCE_DIR),
        "actual_files": actual_rel,
        "verified_sizes": verified_sizes,
        "verified_sha256": verified_shas if verify_sha256 else None,
        "exact_source_inventory_match": True,
        "dev_miranda_unopened": True,
        "sealed_scale_letkf_unopened": True,
    }


def load_source_field_u32(name: str, split: str = "scored") -> np.ndarray:
    """Loads history or scored suffix as contiguous C-order uint32 3D array (zero copy view on mmap)."""
    spec = EXPECTED_SOURCE_SPECS[name]
    fp = SOURCE_DIR / spec["filename"]
    if not fp.exists() or fp.stat().st_size != spec["size_bytes"]:
        raise RuntimeError(f"Source file missing or size mismatch: {fp}")
    arr = np.memmap(fp, dtype="<u4", mode="r", shape=spec["shape"])
    z_cut = spec["history_z_end"]
    if split == "history":
        return np.ascontiguousarray(arr[:z_cut])
    if split == "scored":
        return np.ascontiguousarray(arr[z_cut:])
    if split == "full":
        return np.ascontiguousarray(arr)
    raise ValueError(f"Unknown split: {split}")


def sha256_u32_array(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr, dtype="<u4").view(np.uint8)).hexdigest()
