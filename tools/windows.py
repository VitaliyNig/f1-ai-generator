"""Entry point for the Windows preview."""
import sys

if __name__ == "__main__":
    if len(sys.argv) == 1 or sys.argv[1:] == ["gui"]:
        from f1_ai.gui import main
    else:
        from f1_ai.cli import main
    raise SystemExit(main())
