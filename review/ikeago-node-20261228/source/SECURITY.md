# Security policy

## Reporting a vulnerability

Use GitHub private vulnerability reporting on this repository: the "Security" tab, then "Report a vulnerability". Do not open a public issue for a security problem.

Include what you found, how to reproduce it and the impact. A report is acknowledged within a few days.

## Scope

Consensus and validation code is the critical area: the reference implementations, the vectors and the node in this repository. The miner holds no keys and cannot affect consensus; it is out of scope.

## Verifying releases

Every release publishes `SHA256SUMS` (the SHA-256 of each download) and `SHA256SUMS.minisig2`, its signature by the
project's offline release key (minisign 2 or later). Check both before running anything:

```sh
minisign -Vm SHA256SUMS -P U0yl+SvdJL56HGwCrOtXlldmmrWmZ0v1R6IvjntjaEylwn5ml4vDaVoB
sha256sum -c SHA256SUMS --ignore-missing        # macOS: shasum -a 256 -c SHA256SUMS --ignore-missing
```

Release public key (minisign, key ID 1C7ABE24DD2BF9A5):

```
untrusted comment: minisign2 public key 1C7ABE24DD2BF9A5
U0yl+SvdJL56HGwCrOtXlldmmrWmZ0v1R6IvjntjaEylwn5ml4vDaVoB
```
