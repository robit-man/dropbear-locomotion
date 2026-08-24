# Weight-shift and walking-control citation network

- Review date: 2026-07-29
- Scope: Dropbear control-v1 standing-to-walking transition
- Corpus nodes: REF-014 through REF-021
- Primary evidence only in the synthesized recommendations

## Direct citation edges

These edges were verified in the full papers' reference lists:

```text
REF-014 (feedback-controlled orbital stability)
  ├── cites REF-015 (XCoM / margin of stability)
  └── cites REF-017 (complementary ankle and stepping mechanisms)

REF-018 (CoM-velocity perturbation recovery)
  └── cites REF-015 (XCoM / margin of stability)

REF-021 (nominal vs perturbed foot-placement mapping)
  ├── cites REF-016 (stance-state-conditioned lateral placement)
  └── cites REF-018 (CoM-velocity perturbation recovery)
```

REF-019 and REF-020 are adjacent robotics papers selected because they test
implementable S2S and RL gait architectures on physical Cassie. They are
conceptual bridges, not represented as direct citation children of REF-014.

## Evidence-flow graph

```text
instantaneous mechanical state
REF-015: XCoM = CoM position + velocity / omega
        │
        ├───────────────┐
        ▼               ▼
REF-014: local      REF-018: perturbed humans
orbital stability   direction/speed mechanisms differ
        │               │
        ├──────┐        └─────────────┐
        ▼      ▼                      ▼
REF-017  REF-016                 REF-021
early CoP swing placement       nominal linear map
+ later  uses stance state      fails under larger loss
step       │                      │
        └──┴──────────┬───────────┘
                     ▼
            Dropbear control synthesis
              ┌──────┴──────┐
              ▼             ▼
         REF-019 S2S    REF-020 periodic
         foothold prior force/velocity RL
```

## Cluster interpretation

### Mechanical-state cluster

REF-015 and REF-014 establish why both CoM position and velocity matter and
why stability is a property of a closed-loop hybrid orbit rather than static
pose geometry alone.

### Human-control cluster

REF-016, REF-017, REF-018, and REF-021 show that:

- stance state informs swing placement;
- within-foot CoP and next-foot placement are complementary;
- control differs by direction, speed, and perturbation regime;
- a nominal linear map should not be extrapolated to large disturbances.

### Robot-implementation cluster

REF-019 provides an explicit S2S foothold-feedback implementation with
hardware evidence. REF-020 provides an RL-compatible periodic force/velocity
description with physical hardware demonstrations.

## Citation gaps

- No reviewed source directly tests this architecture on Dropbear's
  closed-linkage plant.
- No reviewed source supplies a control-v1 reachable-footstep set.
- The target paper's cadence prediction has only partial empirical support.
- No source validates a single return-map spectral radius as sufficient for
  fall robustness.
- No source authorizes vision-to-body coupling before the blind body gate.

These gaps are handled as engineering experiments, not paper-backed facts.
