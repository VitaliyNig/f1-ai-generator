"""Entry point for the Windows preview."""
import sys

if __name__ == "__main__":
    # Keep optional external solver modules unchanged on read-only deployments.
    sys.dont_write_bytecode = True
    if len(sys.argv) == 1 or sys.argv[1:] == ["gui"]:
        from f1_ai.gui import main
    else:
        from f1_ai.cli import main
    raise SystemExit(main())
