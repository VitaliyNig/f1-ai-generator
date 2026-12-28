"""Run one whole suite or only changed historical test modules from a trusted checkout."""

from pathlib import Path
import sys
import unittest


def select(root, established):
    def identical(file, candidate):
        prior = candidate / file.relative_to(root)
        return prior.is_file() and prior.read_bytes() == file.read_bytes()

    included = []
    for path in sorted(root.rglob("test*.py")):
        if not any(identical(path, d) for d in established):
            included.append(path)
    return included


def main():
    root = Path(sys.argv[1]).resolve(strict=True)
    established = [Path(arg).resolve(strict=True) for arg in sys.argv[2:]]
    paths = select(root, established)
    if not paths:
        if not established or not any(root.rglob("test*.py")):
            raise SystemExit("Empty suite")
        print("All baseline modules already covered byte for byte")
        return
    sys.path.insert(0, str(root))
    loader = unittest.TestLoader()
    modules = [".".join(p.relative_to(root).with_suffix("").parts) for p in paths]
    tests = unittest.TestSuite(loader.loadTestsFromName(name) for name in modules)

    def identifiers(suite):
        for item in suite:
            if isinstance(item, unittest.TestSuite):
                yield from identifiers(item)
            else:
                yield item.id()

    cases = list(identifiers(tests))
    if not cases or len(cases) != len(set(cases)):
        raise SystemExit("Empty or duplicate test identities")
    result = unittest.TextTestRunner().run(tests)
    if result.testsRun != len(cases) or result.skipped or result.expectedFailures or not result.wasSuccessful():
        raise SystemExit("Check failed or missing coverage")


if __name__ == "__main__":
    main()
