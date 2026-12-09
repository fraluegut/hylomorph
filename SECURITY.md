# Security policy

## Supported versions

Hylomorph Studio is in beta: only the latest release gets fixes.

## Reporting a vulnerability

Please report it privately, not in a public issue: use GitHub's
[private vulnerability reporting](https://github.com/fraluegut/hylomorph/security/advisories/new)
(Security > Report a vulnerability).

Say what is affected, how to reproduce it and what an attacker could do.
You will get an answer within a week; once fixed, the release notes
credit you unless you prefer otherwise.

Of special interest: the update check and download (`src/hylomorph/updates.py`),
the installers and launcher (`packaging/`), plugins loaded from the
plugins folders, and project files (`.hyl`) from untrusted sources.
