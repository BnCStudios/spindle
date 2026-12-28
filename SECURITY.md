# Security Policy

`William-BnCRocks/spindle` is MIT-licensed open source software. Security fixes land on `main`.

## Reporting a vulnerability

Report vulnerabilities privately at
<https://github.com/William-BnCRocks/spindle/security/advisories/new>.
Do not open a public issue, discussion, or pull request for a suspected vulnerability.

Include the affected commit, your operating system and Vulkan driver, reproduction steps, and the impact you observed. Attach a minimal input file when a model or audio file triggers the problem.

## Scope

Model files, tokenizer data, and audio files are untrusted input. Memory safety errors, out-of-bounds GPU access, and unbounded resource use caused by malformed input are in scope.
