# Working agreements

**No improvements without evidence. No regressions without justification.**

1. Physics first. State units, coordinates, conservation laws and boundary conditions.
2. Evidence over assumptions. Identify what was observed and what was inferred.
3. Reproducibility over subjective impressions. Keep original inputs, hashes, seeds, environments and negative results.
4. Generalization over track-specific tuning. Reserve independent holdouts.
5. Stability over unnecessary complexity. Measure convergence, sensitivity and fallback frequency.
6. Transparency over hidden corrections. Report every calibration, fallback and violated bound.
7. Compatibility over unnecessary breaking changes. Version API, data, models and adapters separately.
8. Single source of truth. Editor, CLI and GUI must call the same implementation.
9. Game-independent core. Pass normalized SI inputs and explicit models. Keep formats, controllers and calibration behind adapters.
10. Scientific integrity. Record failures. Faster laps alone cannot establish better racing behavior.

Protect existing editor behavior, native invariants and physical correctness before performance. Measure and obtain explicit approval for regressions. Keep default models stable and experiments opt-in. Separate math, physics, numerical, regression, format and live evidence. Use an RFC for major changes. Preserve baseline criteria and request independent review.

Only synthetic or cleared test inputs belong in Git. Never commit game data, extracted resources, private code, personal paths or local reports. No automatic uploads. Public PRs run on disposable hosted runners without secrets or private access. Never execute package contents. Do not start a game, publish a release or choose licensing terms without owner authorization.
