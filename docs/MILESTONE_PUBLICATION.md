# Checkpoint and visual milestone publication

This document defines the public projection of the write-once execution ledger
and visual provenance archive. It prevents an attractive GIF from being
confused with a verified behavior.

## Two visual streams

Every actor-changing stage produces a genuine simulator GIF, pass or reject,
and records it in `evaluation/visual_provenance/manifest.json`. Those files are
the complete visual research record.

The root README is narrower. It shows only gate-passing, checkpoint-bound
behavior milestones. The newest verified behavior appears first. When a later
checkpoint supersedes a behavior, the earlier verified entry moves down rather
than disappearing.

## Required milestone fields

| Field | Requirement |
|---|---|
| Behavior | support transfer, crouch, radial recovery, or sustained radial ambulation |
| Checkpoint | repository path plus SHA-256 |
| Evaluation | deterministic report path plus SHA-256 |
| Manual gate | actor-only viewer record and result |
| GIF | genuine simulator path plus SHA-256 |
| Capture | wrapper/log SHAs, frames, dimensions, cadence, duration |
| Envelope | directions, speeds or pushes, durations, and horizon |
| Classification | exact PASS label and date |
| Parent | previous verified checkpoint and interface contract |

## Ordering rule

Insert a newly earned milestone immediately below the README heading
“Verified behavior milestones (newest first).” Keep older verified entries
below it in reverse chronological order. A rejected checkpoint belongs only in
the provenance archive and execution ledger.

## Git milestone gate

Before pushing:

1. verify checkpoint, evaluation, GIF, and capture hashes;
2. verify the research manifest and relevant tests;
3. scan the curated public tree for credentials and oversized normal blobs;
4. confirm the README claim matches the exact evaluated envelope;
5. commit checkpoint, evidence, GIF, and README update together;
6. push and independently verify the public branch and rendered GIF.

Publication never promotes a policy. Promotion evidence must already exist.
