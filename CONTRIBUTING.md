# Contributing

Start with the Quick Start and the [benchmark guide](BENCHMARKS.md). Use a topic branch and small commits. New failures need a reproducer. Documentation needs review, GUI changes need functional checks, and refactors need equivalence evidence. Measure performance changes on matched workloads.

For a new feature, show correctness and contract coverage. Mathematical changes need analytical and numerical checks. Physics changes also need track comparisons. Gameplay claims require live evidence. Adapter changes require resource and build checks. Security changes need a threat assessment and a regression test. Maintainers can run private tests after reviewing the code. No one needs to upload a game or use a particular development tool.

Open an [RFC](research/RFC.md) for a major change. Include the hypothesis, implementation and rejection criteria. Preserve negative results. Submit experiments separately from changes to the default model. Automated contributions follow the same rules.

Use SemVer for the package and separate API and adapter identifiers. Document breaking changes, upgrades and rollback. Pin production consumers to a reviewed commit. When updating a dependency, verify upstream provenance, wheel hashes, licenses and transitive runtimes, then rerun A/B and affected C checks. Change the CI lock and acceptance criteria only in independently reviewed changes.
