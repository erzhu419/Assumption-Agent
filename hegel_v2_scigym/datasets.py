"""
Leak-Proof Source-Only SciGym-SBML Dataset Extractor & Strict Blind-Split Inventory Auditor.

Split Contract (immutable hash-order partition of the 137 `h4duan/scigym-sbml` `small` models):
  - Source (`35` models): ONLY split extracted to `hegel_v2_data/scigym_source_only/`!
  - Reserved Dev (`45` models): ONLY folder names recorded in `split_manifest_v1.json`; 0 bytes on disk!
  - Reserved Sealed-Small (`57` models): ONLY folder names recorded; 0 bytes on disk!
  - Reserved Sealed-Large (`213` models): `large` parquet is NEVER downloaded!

Immediately deletes the temporary `small` parquet file after extracting ONLY the 35 Source folders.
Refuses to overwrite an existing frozen `split_manifest_v1.json`.
"""

import hashlib
import json
import tempfile
import urllib.request
from pathlib import Path
import pyarrow.parquet as pq

WORKTREE = Path(__file__).resolve().parent.parent
DATA_ROOT = WORKTREE / "hegel_v2_data"
SOURCE_DIR = DATA_ROOT / "scigym_source_only"
MANIFEST_PATH = Path(__file__).resolve().parent / "split_manifest_v1.json"

SMALL_PARQUET_URL = "https://huggingface.co/datasets/h4duan/scigym-sbml/resolve/main/data/small-00000-of-00001.parquet"
SPLIT_SALT = "hegel_v2_scigym_split_v1"
N_SOURCE = 35
N_DEV = 45


def _split_key(folder_name: str) -> str:
    return hashlib.sha256(f"{folder_name}|{SPLIT_SALT}".encode("utf-8")).hexdigest()


def extract_source_only_if_needed() -> dict:
    """
    If frozen manifest already exists, validates Source inventory with full SHA-256 verification
    (never mutates or overwrites a frozen manifest). Otherwise downloads `small` parquet to a temp
    file, creates the frozen split manifest, writes ONLY the 35 Source BioModels, and deletes the
    temp parquet immediately.
    """
    if MANIFEST_PATH.is_symlink():
        raise RuntimeError(f"Symlinked manifest path is forbidden: {MANIFEST_PATH}")
    if MANIFEST_PATH.exists():
        return audit_source_only_inventory(verify_sha256=True)

    if DATA_ROOT.is_symlink() or SOURCE_DIR.is_symlink():
        raise RuntimeError(f"Symlinked data directory is forbidden: {DATA_ROOT}")
    SOURCE_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="scigym_extract_") as td:
        pq_path = Path(td) / "small.parquet"
        req = urllib.request.Request(SMALL_PARQUET_URL, headers={"User-Agent": "hegel-v2-scigym"})
        with urllib.request.urlopen(req, timeout=120) as resp, pq_path.open("wb") as out_f:
            h = hashlib.sha256()
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out_f.write(chunk)
                h.update(chunk)
        parquet_sha = h.hexdigest()

        table = pq.read_table(pq_path)
        cols = set(table.column_names)
        required_cols = {"folder_name", "truth_xml", "partial", "truth_sedml"}
        if not required_cols.issubset(cols):
            raise RuntimeError(f"Unexpected parquet columns: {sorted(cols)}")

        n_rows = table.num_rows
        folder_names = [str(table["folder_name"][i].as_py()) for i in range(n_rows)]
        order = sorted(range(n_rows), key=lambda idx: (_split_key(folder_names[idx]), folder_names[idx]))

        source_idxs = order[:N_SOURCE]
        dev_idxs = order[N_SOURCE : N_SOURCE + N_DEV]
        sealed_small_idxs = order[N_SOURCE + N_DEV :]

        source_names = sorted(folder_names[i] for i in source_idxs)
        dev_names = sorted(folder_names[i] for i in dev_idxs)
        sealed_small_names = sorted(folder_names[i] for i in sealed_small_idxs)

        source_set = set(source_names)
        source_file_shas = {}
        for i in source_idxs:
            fname = folder_names[i]
            fdir = SOURCE_DIR / fname
            fdir.mkdir(parents=True, exist_ok=True)
            t_xml = str(table["truth_xml"][i].as_py())
            p_xml = str(table["partial"][i].as_py())
            sedml = str(table["truth_sedml"][i].as_py())
            (fdir / "truth.xml").write_text(t_xml, encoding="utf-8")
            (fdir / "partial.xml").write_text(p_xml, encoding="utf-8")
            (fdir / "truth.sedml").write_text(sedml, encoding="utf-8")
            source_file_shas[fname] = {
                "truth_xml_sha256": hashlib.sha256(t_xml.encode("utf-8")).hexdigest(),
                "partial_xml_sha256": hashlib.sha256(p_xml.encode("utf-8")).hexdigest(),
                "truth_sedml_sha256": hashlib.sha256(sedml.encode("utf-8")).hexdigest(),
            }

        for child in list(SOURCE_DIR.iterdir()):
            if child.name not in source_set:
                raise RuntimeError(f"Unexpected non-source entry in {SOURCE_DIR}: {child.name}")

        manifest = {
            "dataset": "h4duan/scigym-sbml",
            "split_salt": SPLIT_SALT,
            "small_parquet_sha256": parquet_sha,
            "total_small_models": n_rows,
            "counts": {
                "source": len(source_names),
                "reserved_dev": len(dev_names),
                "reserved_sealed_small": len(sealed_small_names),
                "reserved_sealed_large_undownloaded": 213,
            },
            "source_models": source_names,
            "reserved_dev_models": dev_names,
            "reserved_sealed_small_models": sealed_small_names,
            "source_file_sha256": source_file_shas,
        }
        with MANIFEST_PATH.open("x", encoding="utf-8") as mf:
            mf.write(json.dumps(manifest, indent=2))

    return audit_source_only_inventory(verify_sha256=True)


def load_split_manifest() -> dict:
    if MANIFEST_PATH.is_symlink():
        raise RuntimeError(f"Symlinked manifest path is forbidden: {MANIFEST_PATH}")
    if not MANIFEST_PATH.exists():
        raise RuntimeError(f"Split manifest not found: {MANIFEST_PATH}")
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def audit_source_only_inventory(verify_sha256: bool = True) -> dict:
    """Dynamically verifies ONLY the 35 Source folders exist, zero symlinks, and ZERO Dev/Sealed/parquet files exist."""
    manifest = load_split_manifest()
    if not DATA_ROOT.exists() or DATA_ROOT.is_symlink():
        raise RuntimeError(f"Missing or symlinked data root: {DATA_ROOT}")
    if not SOURCE_DIR.exists() or SOURCE_DIR.is_symlink():
        raise RuntimeError(f"Missing or symlinked Source dir: {SOURCE_DIR}")

    all_entries = list(DATA_ROOT.rglob("*"))
    if any(p.is_symlink() for p in all_entries):
        syms = [str(p) for p in all_entries if p.is_symlink()]
        raise RuntimeError(f"Symlink entries are forbidden under {DATA_ROOT}: {syms[:10]}")

    all_files = [p for p in all_entries if p.is_file()]
    if any(p.suffix.lower() == ".parquet" for p in all_files):
        raise RuntimeError(f"Raw parquet file left on disk under {DATA_ROOT}!")

    reserved = set(manifest["reserved_dev_models"]) | set(manifest["reserved_sealed_small_models"])
    actual_folders = sorted(p.name for p in SOURCE_DIR.iterdir() if p.is_dir())
    leaked = sorted(set(actual_folders) & reserved)
    if leaked:
        raise RuntimeError(f"Reserved Dev/Sealed BioModels found on disk: {leaked}")
    expected_source = sorted(manifest["source_models"])
    if actual_folders != expected_source:
        raise RuntimeError(f"Source inventory mismatch: actual={len(actual_folders)} expected={len(expected_source)}")

    expected_rel_set = set()
    for fname in expected_source:
        for fn in ("truth.xml", "partial.xml", "truth.sedml"):
            fp = SOURCE_DIR / fname / fn
            if not fp.exists() or fp.is_symlink():
                raise RuntimeError(f"Missing or symlinked required Source file: {fp}")
            expected_rel_set.add(str(fp.relative_to(DATA_ROOT)))
            if verify_sha256:
                digest = hashlib.sha256(fp.read_bytes()).hexdigest()
                key = fn.replace(".", "_") + "_sha256"
                exp = manifest["source_file_sha256"][fname][key]
                if digest != exp:
                    raise RuntimeError(f"SHA-256 mismatch on {fp}: {digest} != {exp}")

    actual_rel_set = {str(p.relative_to(DATA_ROOT)) for p in all_files}
    if actual_rel_set != expected_rel_set:
        extra = sorted(actual_rel_set - expected_rel_set)
        raise RuntimeError(f"Unexpected extra files under {DATA_ROOT}: {extra[:10]}")

    return {
        "source_dir": str(SOURCE_DIR),
        "source_count": len(actual_folders),
        "reserved_dev_count": len(manifest["reserved_dev_models"]),
        "reserved_sealed_small_count": len(manifest["reserved_sealed_small_models"]),
        "reserved_sealed_large_undownloaded": manifest["counts"]["reserved_sealed_large_undownloaded"],
        "exact_source_inventory_match": True,
        "dev_and_sealed_zero_bytes_on_disk": True,
        "sha256_verified": verify_sha256,
    }


def iter_source_instances() -> list[dict]:
    """Returns deterministic list of the 35 Source BioModel instances."""
    manifest = load_split_manifest()
    out = []
    for fname in sorted(manifest["source_models"]):
        fdir = SOURCE_DIR / fname
        out.append({
            "model_id": fname,
            "truth_xml_path": fdir / "truth.xml",
            "partial_xml_path": fdir / "partial.xml",
            "sedml_path": fdir / "truth.sedml",
        })
    return out


if __name__ == "__main__":
    inv = extract_source_only_if_needed()
    print(json.dumps(inv, indent=2))
