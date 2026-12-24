"""Offline Three-Gate Audit Toolkit, Cycle 42, Track 42-2.

With the package directory copied into the interpreter's site-packages, run
    python3 -I -B -W error -m exit2_audit_toolkit run --out results
    python3 -I -B -W error -m exit2_audit_toolkit audit-table --input table.json --out audit.json

For a bare directory export, isolated Python excludes the current directory
from module discovery. Use the directory entry point directly from its parent
    python3 -I -B -W error exit2_audit_toolkit run --out results
    python3 -I -B -W error exit2_audit_toolkit audit-table --input table.json --out audit.json

Both entry points run offline with Python 3.10+ and its standard library.
"""
__version__ = "1.0.0"
