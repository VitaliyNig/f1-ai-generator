"""Entry point for the Windows preview."""

import sys

if __name__ == "__main__":
    # Keep optional external solver modules unchanged on read-only deployments.
    sys.dont_write_bytecode = True
    if sys.argv[1:] == ["--check-gui"]:
        from gui_smoke import check

        check()
        raise SystemExit(0)
    if sys.argv[1:] == ["--check-pit"]:
        import json
        from f1_ai.games.f1_25.clearance import Surface
        from f1_ai.games.f1_25.pit_audit import backend

        version = backend()
        sample = Surface.from_triangles([[[0, 0, 0], [0, 0, 2], [2, 0, 0]]], ["SDT+"])
        y, code, ok = sample.ground_hit([[0.5, 0, 0.5], [3, 0, 3]], infer_seams=False)
        if ok.tolist() != [True, False] or code[0] != "SDT+" or abs(float(y[0])) > 1.0e-6:
            raise SystemExit("Failed the PIT surface check")
        print(json.dumps(dict(embreex=version, status="Passed", probes=len(ok))))
        raise SystemExit(0)
    if sys.argv[1:] == ["--check-solver"]:
        import json
        from f1_ai.core.solver_runtime import ipopt

        solver = ipopt()

        x = solver.SX.sym("x")
        nlp = solver.nlpsol(
            "check",
            "ipopt",
            {"x": x, "f": (x - 2) ** 2},
            {"print_time": False, "ipopt.print_level": 0, "ipopt.sb": "yes"},
        )
        result = float(nlp(x0=0)["x"])
        if not nlp.stats()["success"] or abs(result - 2) > 1e-8:
            raise SystemExit("IPOPT failed the preview startup check")
        print(
            json.dumps(
                {"casadi": solver.__version__, "ipopt_status": nlp.stats()["return_status"], "minimum_at": result}
            )
        )
        raise SystemExit(0)
    dropped = len(sys.argv) == 2 and sys.argv[1].lower().endswith((".zip", ".swoftyaddon"))
    if len(sys.argv) == 1 or sys.argv[1] == "gui" and len(sys.argv) <= 3 or dropped:
        # A double-click has a private console, a terminal invocation does not.
        if sys.platform == "win32" and getattr(sys, "frozen", False):
            import ctypes

            processes = (ctypes.c_ulong * 2)()
            kernel = ctypes.windll.kernel32
            kernel.GetConsoleWindow.restype = ctypes.c_void_p
            if kernel.GetConsoleProcessList(processes, 2) == 1:
                window = kernel.GetConsoleWindow()
                if window:
                    ctypes.windll.user32.ShowWindow(ctypes.c_void_p(window), 0)
        from f1_ai.gui import main

        raise SystemExit(main(sys.argv[-1] if dropped or len(sys.argv) == 3 else None))
    else:
        from f1_ai.cli import main
    raise SystemExit(main())
