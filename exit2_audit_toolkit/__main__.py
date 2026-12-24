"""See the package docstring for isolated module and directory invocations."""
if __package__:
    from .cli import main
else:
    import sys
    from pathlib import Path

    # Resolve the explicitly requested export even under -I, without PYTHONPATH.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from exit2_audit_toolkit.cli import main

if __name__ == "__main__":
    main()
