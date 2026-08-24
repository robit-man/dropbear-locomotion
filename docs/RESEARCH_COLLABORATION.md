# Research collaboration and handoff protocol

This repository is designed for researchers and engineering agents to continue
work without relying on private chat history. It separates current authority,
historical evidence, literature findings, implementation, and high-volume run
data so a new contributor can see both what was learned and what remains open.

## Resume in ten minutes

1. Read `AGENTS.md` and the header plus latest entries in
   `locomotion-upgrade-research/CURRENT_EXECUTION_STATE.md`.
2. Confirm that the ledger's referenced artifacts exist and match their
   recorded SHA-256 values. If they disagree, stop and record the correction.
3. Read only the directive and research records linked by the current blocker
   and next action. Do not redo the full literature review after a handoff.
4. Inspect live processes and existing output paths before launching anything.
5. Write the question you are taking, your bounded scope, and the evidence that
   will decide it. Then make the smallest reversible change or test.

The current ledger is append-only evidence. Its header should summarize the
latest verified state, while dated entries retain every failed and successful
action. A later entry corrects an error; history is never rewritten.

## Where information belongs

| Information | Durable location |
|---|---|
| Current stage, process state, blocker, authority, next action | `docs/locomotion-upgrade-research/CURRENT_EXECUTION_STATE.md` |
| Mechanical, action, reset, reward, and curriculum requirements | `docs/locomotion-upgrade-research/` |
| External paper/source metadata and acquisition provenance | `.aiwg/research/sources/` |
| Claim-bounded notes for one source | `.aiwg/research/findings/` |
| Source-quality assessment | `.aiwg/research/quality-assessments/` |
| Cross-source synthesis or gap review | `.aiwg/research/reports/` |
| One run's hypothesis, setup, outputs, and disposition | `docs/locomotion-upgrade-research/experiments/` |
| Deterministic machine-readable evidence | `evaluation/` |
| Genuine simulator visuals and their provenance | `evaluation/visual_provenance/` and `media/` |
| Reusable code and tests | `dropbear_walk/`, `scripts/`, and `tests/` |

## Expose the decision before coding

Every material branch should answer one explicit question. Add this structure
to the execution ledger before or with the first implementation action:

```markdown
### <timestamp> — <decision title>

- Question: <one falsifiable unresolved question>
- Current blocker: <why the current evidence cannot decide it>
- Options: <A>, <B>, <C>
- Evidence: <artifact paths/SHAs and research REF IDs>
- Decision: <selected option and classification>
- Rejected for now: <other options and why>
- Rollback/stop condition: <measurement that rejects the choice>
- Smallest next gate: <one test, static check, or bounded run>
- Non-authority: <what this decision explicitly does not permit>
```

A proposal stays `PROPOSED` until direct evidence grants its next bounded
action. Static tests authorize only the next declared gate; a viewer impression
or a GIF does not promote a checkpoint.

## Add research as a reviewable bundle

Use the next unused `REF-NNN` (the current corpus ends at `REF-044` at this
snapshot). A minimum contribution contains:

- `.aiwg/research/sources/REF-NNN-metadata.md` with title, authors, date,
  stable URL/DOI, access mode, acquisition date, and file/hash when retained;
- `.aiwg/research/findings/REF-NNN.md` separating source claims, limitations,
  local relevance, and unsupported extrapolation;
- `.aiwg/research/quality-assessments/REF-NNN-assessment.yaml` stating evidence
  quality and why;
- a link from the relevant report, provenance register, or open decision.

Use `.aiwg/research/README.md` for field-level guidance. If several sources
change an engineering choice, add or amend a synthesis report and then update
the corresponding directive. Literature evidence informs a decision; it does
not itself authorize a training run or checkpoint.

Any edit under `.aiwg/research/` or
`docs/locomotion-upgrade-research/` (except the execution ledger) requires an
immediate full rebuild and verification of
`docs/locomotion-upgrade-research/RESEARCH_ARTIFACTS.sha256`, followed by the
new manifest SHA/count in the execution ledger.

## Coordinate concurrent work

Before mutating shared files or launching compute, record:

- the owned question and paths;
- the expected write-once output names;
- the GPU broker lease/lane if CUDA is involved;
- the stop condition and expected handoff time.

Keep changes narrow, preserve unrelated staged work, and never overwrite an
existing evaluation, checkpoint, GIF, or provenance entry. If two contributors
need the same file or output path, reconcile scope in the ledger first.

## Complete handoff checklist

A contributor is finished only when another researcher can proceed from disk:

- the ledger header reflects the latest verified stage and process state;
- the journal names exact commands/actions, artifacts, SHAs, and direct result;
- every outcome is honestly `PASS`, `REJECT`, `DIAGNOSTIC`, `BLOCKED`, or
  `PENDING`;
- rejected alternatives and rollback evidence remain available;
- the next action is one bounded command/edit and its authority is explicit;
- research, experiment, evaluation, checkpoint, and visual indexes link all
  new artifacts;
- tests/manifests were run and their failures are recorded, not hidden;
- no token, credential, transient environment, or private endpoint is staged.

For the public repository's data-selection rules and raw-artifact inventory,
see `docs/PUBLICATION_SCOPE.md`.

## Publish behavior milestones

Use `docs/MILESTONE_PUBLICATION.md` for checkpoint/GIF releases. Every
actor-changing stage belongs in the visual provenance archive even when
rejected. Only a checkpoint that has already passed deterministic and manual
actor-only gates may enter the root README behavior chain. Insert new verified
behavior at the top, retain older verified entries below it, and push the
checkpoint, evaluation, GIF, hashes, and README claim as one milestone.
