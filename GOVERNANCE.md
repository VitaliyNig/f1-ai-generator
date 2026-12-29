# Governance

CODEOWNERS identifies the maintainer. Contributors propose changes in Issues and Pull Requests. A change to a default needs independent review, reproducible evidence, compatibility checks, no unexplained regression and explicit acceptance of measured trade-offs. CI cannot approve a change. Experiments may remain opt-in with a documented scope.

Repository administrators should require the evidence check, current branch, owner review and resolved conversations, and prohibit force pushes and deletion. Hosting-plan restrictions currently prevent enforcement on this private staging repository. Keep promotion manual. Before public submissions, enforce these rules and separate trusted comparison from contributor-controlled workflow code.

Stable tags and releases require provenance review, dependency notices, checksums and documented rollback. Retain the last stable version for users. There is no stable release yet.
