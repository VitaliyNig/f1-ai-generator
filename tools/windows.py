"""Entry point for the Windows preview."""
import sys

if __name__ == "__main__":
    # Keep optional external solver modules unchanged on read-only deployments.
    sys.dont_write_bytecode = True
    if sys.argv[1:] == ["--check-solver"]:
        import json
        import casadi as solver

        x = solver.SX.sym("x")
        nlp = solver.nlpsol("check", "ipopt", {"x": x, "f": (x - 2) ** 2},
                             {"print_time": False, "ipopt.print_level": 0, "ipopt.sb": "yes"})
        result = float(nlp(x0=0)["x"])
        if not nlp.stats()["success"] or abs(result - 2) > 1e-8:
            raise SystemExit("IPOPT failed the preview startup check")
        print(json.dumps({"casadi": solver.__version__, "ipopt_status": nlp.stats()["return_status"],
                          "minimum_at": result}))
        raise SystemExit(0)
    if len(sys.argv) == 1 or sys.argv[1:] == ["gui"]:
        from f1_ai.gui import main
    else:
        from f1_ai.cli import main
    raise SystemExit(main())
