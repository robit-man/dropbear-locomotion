# Dropbear research corpus drop zone

This directory holds external evidence in a form that another researcher can
audit without reading the full execution history. It is an evidence layer, not
a place to grant runtime, checkpoint, or curriculum authority.

## Layout

- `sources/`: one `REF-NNN-metadata.md` acquisition/provenance record per
  source;
- `findings/`: one claim-bounded `REF-NNN.md` analysis per source;
- `quality-assessments/`: one `REF-NNN-assessment.yaml` quality record per
  source;
- `reports/`: cross-source syntheses, citation/gap reviews, and implications
  for an explicit open decision.

The existing corpus spans `REF-014` through `REF-062`; allocate the next unused
ID rather than renumbering or replacing an older source.

## Minimum source bundle

Every new source should record:

1. bibliographic identity, authors, publication date, venue, DOI or stable URL;
2. access date and whether evidence came from full text, abstract, metadata, or
   a secondary description;
3. local file and SHA-256 when a source file is retained;
4. methods, population/system, intervention, comparator, and measured outcomes
   relevant to the cited claim;
5. limitations, conflicts, replication status, and applicability gap to
   Dropbear;
6. a quality grade with a short justification;
7. the exact repository decision, hypothesis, observation, or reward term the
   evidence supports or challenges.

Distinguish direct source claims from local inference. Quote sparingly and
prefer paraphrase with section, figure, equation, or page pointers.

## From evidence to engineering

1. Add the complete source bundle.
2. Link it from an existing or new report when it changes a cross-source
   conclusion.
3. Link that conclusion from the relevant locomotion directive or open decision.
4. Record the decision and non-authority boundary in
   `docs/locomotion-upgrade-research/CURRENT_EXECUTION_STATE.md`.
5. Only then implement the smallest evidence-discriminating test.

Research may be contributed without any code change. A useful research-only
handoff identifies the open question, competing interpretations, evidence
quality, and the next measurement that would discriminate them.

## Integrity

After any addition or edit in this directory, rebuild the complete manifest
from repository root:

```bash
{
  find docs/locomotion-upgrade-research -type f \
    ! -name CURRENT_EXECUTION_STATE.md \
    ! -name RESEARCH_ARTIFACTS.sha256 -print0
  find .aiwg/research -type f -print0
} | sort -z | xargs -0 sha256sum \
  > docs/locomotion-upgrade-research/RESEARCH_ARTIFACTS.sha256

sha256sum -c \
  docs/locomotion-upgrade-research/RESEARCH_ARTIFACTS.sha256
```

Record the resulting manifest SHA-256 and artifact count in the execution
ledger before another material action.
