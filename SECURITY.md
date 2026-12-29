# Security

Report vulnerabilities privately through GitHub's private security reporting when available. Otherwise contact the repository owner privately. Withhold exploit details, raw archives, usernames and local paths from public issues.

Treat every track as untrusted. The ZIP reader reads only declared metadata and selected ERP records in memory. It checks paths, symlinks, encryption, codec, member counts, size ratios and expansion limits. The ERP reader bounds index and selected fragment sizes and validates the resource checksum. MD5 here detects format corruption. It provides no authenticity guarantee. The reader does not install mods or load code from packages. Reject ambiguous routes and unknown builds for generation. Use an isolated, resource-limited account for untrusted inputs. Resource bounds and synthetic tests cannot establish complete parser safety.

CI uses read-only hosted jobs, pinned actions and Linux wheel hashes, without retained checkout credentials, secrets, shared caches, live game data or self-hosted runners. Treat all PR outputs and artifacts as untrusted. A fresh hosted job recomputes the reference and compares a size-limited JSON report without checking out the candidate. A contributor can fabricate a report or propose workflow changes. Require owner review of both code and workflows. For a release, independently reproduce results on a reviewed SHA in a separate trusted environment. A PR can modify files on its own runner. Never grant a privileged workflow access to its workspace. There is no automatic publish or merge.

Local calculations are offline. Full reports may contain geometry. Review even the redacted ZIP before sharing.
