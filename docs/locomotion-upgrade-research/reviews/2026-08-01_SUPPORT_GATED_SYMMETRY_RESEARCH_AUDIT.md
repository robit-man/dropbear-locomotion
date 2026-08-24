# Support-gated symmetry and gait-control research audit

Date: 2026-08-01
Scope: `dropbear-control-v1`, planted reciprocal transfer through flat
bilateral walking
Review type: independent biomechanics, hybrid-control, and locomotion-policy
literature audit reconciled against the current repository
Code, training, simulation, or viewer changes made by this review: none

## Executive verdict

**The control strategy is research-aligned in architecture, but behavior is
still a no-go at T0a.**

The research supports the project's central decomposition:

1. establish a physically loaded standing policy;
2. acquire measured reciprocal support transfer while both feet stay planted;
3. prove that one leg accepts load before allowing the other leg to release;
4. acquire bilateral lift, clearance, touchdown, and double-support return;
5. only then learn low-speed flat walking and later robustness.

This ordering prevents a phase oscillator, knee-motion reward, or terrain
challenge from masquerading as bilateral gait. Human balance research and
robotic locomotion research both support a rhythmic prior closed by measured
state/contact feedback. Recent symmetry work supports strict equivariance or
carefully mirrored augmentation to prevent exploration from settling into a
chiral local optimum.

The current `causal-planted-transfer-fsm-v3` architecture repairs the four
blocking defects identified in the first audit:

- timeout is fail-closed and cannot advance phase;
- proof requires dwell, hysteresis, exact-four-foot current normal load,
  bilateral contact, and physical-validity checks;
- the feed-forward actor observes the finite-state gate;
- runtime and deterministic evaluation share one causal current-step load
  estimator.

That is an architectural pass, not a learned-policy pass. Exact parent
`model_74.pt` produces no FSM-v3 support proof and terminates at the first
failed request. No v3 child, adjacent deterministic pair, or manual-path
candidate has passed. The policy must remain in T0a.

A new integration blocker also exists: the v3 T0a actor/critic widths are
`117/131`, while downstream promotion and T0b paths still describe the old
`108/122 -> 110/124` transition. The causal columns should persist and T0b
should append its two channels as `117/131 -> 119/133`. Silently deleting
learned causal state at a stage boundary is not function-preserving.

## Question answered

The user asked whether the project is on track for robust, symmetric,
natural-looking locomotion and whether a biologically inspired support
oscillator is appropriate.

The answer is **yes on direction, no on demonstrated behavior**:

- A support oscillator is useful as a requested rhythm, but only when phase
  progression is conditioned on measured bilateral milestones.
- COM position alone is insufficient. COM position and velocity, capture
  margin, center of pressure, upper-torso orientation/rate, foot load, contact
  state, and step/event history play complementary roles.
- Symmetry must shape the policy, data, reset cohorts, rewards, and evaluation;
  it must not merely penalize unequal knee angles.
- Planted transfer, full single support, foot flight, and walking are distinct
  physical achievements and need separate promotion gates.
- Terrain and pushes are valuable for later robustness but are poor tools for
  repairing an unproven nominal bilateral support transition.

## Evidence synthesis

### 1. Measured support transfer must precede swing

Walking is a hybrid process: continuous body dynamics alternate with discrete
contact transitions. A request clock alone says what should happen, not what
did happen. A policy can match phase or move a knee while leaving the same leg
loaded, dragging a foot, or remaining in double support.

Human gait literature reports coordinated unloading of the trailing limb and
loading of the accepting limb during double-support transition. Sensory
feedback strongly modulates stance-to-swing timing and phase adaptation.
Robot CPG studies likewise use contact or posture feedback to reset or
modulate the oscillator rather than treating time as proof of a transition.

For Dropbear this supports a causal sequence:

```text
valid double support
  -> accepting-side load transfer with continuous dwell
  -> support proof latched for this half-cycle
  -> only then permit opposite-side release
  -> whole-foot clearance
  -> unambiguous touchdown
  -> valid double-support return
  -> mirrored half-cycle
```

Timeout must fail, recover, or terminate. It must never release the gate.

Primary evidence:

- Pang and Yang describe the mechanical/energetic significance of the
  double-support transition in human walking
  ([PubMed](https://pubmed.ncbi.nlm.nih.gov/11034628/)).
- Sinkjaer et al. and af Klint et al. document strong load/sensory feedback
  effects in stance-to-swing control
  ([institutional record](https://vbn.aau.dk/en/publications/major-role-for-sensory-feedback-in-soleus-emg-activity-in-the-sta/),
  [Journal of Neurophysiology](https://doi.org/10.1152/jn.91175.2008)).
- Aoi et al. show phase-reset/reflex mechanisms improving bipedal adaptation
  ([Robotics and Autonomous Systems](https://doi.org/10.1016/j.robot.2011.12.005)).
- Contact-conditioned policy learning explicitly represents contact timing
  and location and reports gains over velocity-only conditioning in bipedal
  simulation ([arXiv](https://arxiv.org/abs/2408.00776)).

### 2. Oscillators are rhythmic priors, not gait certificates

CPGs and trajectory generators reduce the search burden by providing phase,
reciprocity, and smoothness. Multiple biped and legged-robot studies show that
feedback-coupled oscillators can adapt phase and posture. That supports the
project's mirrored support clock and later bounded touchdown correction.

The key limitation is observability: the actor must see requested phase,
measured support, target error, waiting/latch/failure state, and enough event
context to understand a held phase. Otherwise the same phase value aliases
approach, failed transfer, completed transfer, and return-to-support.

Relevant primary sources include:

- feedback-stabilized biped CPG work by Aoi and colleagues
  ([Adaptive Behavior](https://doi.org/10.1163/156855308X3689785));
- learned frequency/adaptation in biped locomotion by Nakanishi et al.
  ([author manuscript](https://www.cs.cmu.edu/~garthz/research/biped/pubs/nakanishi-final-hum04.pdf));
- reinforcement learning of CPG parameters by Matsubara et al.
  ([Robotics and Autonomous Systems](https://doi.org/10.1016/j.robot.2006.05.012));
- sensor-driven neural locomotion control by Manoonpong et al.
  ([PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC1914373/));
- neuromuscular/reflex walking models by Dzeladini et al.
  ([Frontiers](https://doi.org/10.3389/fnhum.2014.00371)).

There is meaningful dissent: Cassie policies have learned multiple real
bipedal gaits from probabilistic periodic force/velocity rewards without the
exact fail-closed FSM used here
([Siekmann et al.](https://arxiv.org/abs/2011.01387)). That demonstrates that
open-loop periodic reward composition can work on a mature platform. It does
not show that elapsed phase is a safe support proof for this closed-chain
mechanism after repeated observed chiral failure. The conservative FSM is a
project-specific safety and identifiability choice.

### 3. COM/capture/pressure feedback must be support-relative

Human walking stability cannot be reduced to pinning COM at a fixed point.
Foot placement based on COM state at midstance can stabilize a periodic
walking orbit, and the required feedback changes with cadence. Center-of-
pressure/ankle action and later foot placement are complementary mechanisms.

For Dropbear:

- during standing and T0a, control whole-body COM, lower-torso projection,
  capture state, and pressure center relative to the measured foot polygon;
- allow transient COM motion needed for recovery and transfer;
- retain dense loaded upper-torso height and corrected upper-torso
  orientation/rate so knee-fold collapse cannot score as stability;
- during T1, require COM and capture point inside the accepting sole before
  the opposite leg can release;
- during T3, make accumulated displacement observable before using an
  anchored trajectory cost.

Primary evidence:

- Reimann and Bruijn model stable walking as a hybrid system with
  COM-position/velocity feedback controlling foot placement and show cadence
  dependence ([PLOS Computational Biology](https://doi.org/10.1371/journal.pcbi.1011861)).
- Reimann et al. describe complementary center-of-pressure and foot-placement
  mechanisms ([PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC5325219/)).
- Wang and Srinivasan analyze step-to-step transition mechanics and energetic
  consequences ([PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC4190959/)).

These sources support the feedback structure, not Dropbear's exact numerical
margins or angle limits.

### 4. Symmetry should be structural and measured anatomically

Plain task reward admits asymmetric local optima. A policy can move forward
with one active leg, a straight loaded leg, a shuffle, unequal contact times,
or persistent torso lean. Penalizing instantaneous joint differences is not
enough because a correct gait is symmetric under a left/right reflection plus
half-cycle shift, not at the same instant.

The project is aligned by using:

- a tested observation/action mirror transform;
- balanced `0.0/0.5` chirality cohorts on each rank;
- mirror projection/augmentation at the actor;
- mirror-defined appended FSM channels;
- explicit anatomical left/right contact reduction;
- separate per-side event and failure metrics.

Strict equivariance has improved sample efficiency, gait quality, robustness,
and real deployment in recent locomotion comparisons
([Su et al., IROS 2024](https://arxiv.org/abs/2403.17320)). Earlier work also
demonstrated symmetric low-energy locomotion using symmetry loss plus gradually
removed assistance
([Yu et al.](https://doi.org/10.1145/3197517.3201397)).

The caveat is real plant asymmetry. Do not hide it by forcing raw motors to be
identical. First measure plant asymmetry. If compensation is needed, expose a
signed, mirrored dynamics-context observation or adaptation latent; preserve
equivariance with respect to that observed context.

## Current implementation alignment

| Mechanism | Current status | Audit decision |
|---|---|---|
| Exact control-v1 plant/action split | Pinned mechanism, 22 body motors, six neck sidecar actuators, passive/closure coordinates excluded | **ALIGNED** |
| Physical foot load | Current sample, exact four named bodies, positive world-Z normal force, explicit anatomical reduction | **ALIGNED for flat ground**; terrain needs verified surface normals |
| T0a timeout | Failure latch holds pre-transition phase and active lane terminates | **RESOLVED IN ARCHITECTURE** |
| Support proof | Dwell, hysteresis, bilateral contact, total load, geometry/torso/height/speed/clearance/contact validity | **RESOLVED IN ARCHITECTURE** |
| Hybrid observability | Nine mirror-defined FSM channels | **RESOLVED IN ARCHITECTURE** |
| Runtime/evaluator parity | Shared current-frame estimator and causal event trace | **RESOLVED IN ARCHITECTURE** |
| Reset sole baseline | Early bilateral loaded sample only; airborne/late fall rejected | **ALIGNED** |
| Symmetric actor | Mirror projection plus augmentation/loss and per-channel transform | **ALIGNED**; critic/reward/rank parity still needs numeric audit |
| Learned T0a response | No passing FSM-v3 child | **NO-GO** |
| Downstream stage interface | Old widths conflict with v3 `117/131` | **DIVERGES / BLOCKER**; carry v3 columns and append T0b as `119/133` |
| Evaluation evidence | No adjacent v3 pair, no exact manual review | **NO-GO** |
| Terrain/push curriculum | Disabled during gait foundation | **ALIGNED** |

## Required acquisition and promotion measurements

### T0a planted reciprocal transfer

Promotion must use teacher/controller-free deterministic populations and
report anatomical sides separately. At minimum require:

- no gate timeout or phase crossing without prior proof;
- at least 10 causal completions per leg per 20-second episode;
- left/right completion and milestone ratios at least `0.90`;
- both feet planted: no flight, touchdown, overlap, crossing, or penetration;
- bilateral contact and planted-load fractions at least `0.98`;
- target-versus-measured support error, sine/cosine response, static bias, and
  phase lag;
- torso pitch/roll, angular rate, loaded upper-torso height, COM/capture/
  lower-torso polygon margins, pressure error, root drift, and knee flexion;
- energy/effort and action-rate diagnostics, but never at the expense of
  corrective recovery;
- identical nominal, boundary, and standing-retention protocols for adjacent
  checkpoints;
- exact checkpoint path/SHA and a real loaded-reset manual-path review.

At final T0a amplitude `0.15`, each leg must repeatedly fall below `0.45`
load share while the other exceeds `0.55` with valid total load. This proves a
meaningful planted transfer, not full single support.

### T1/T2 support and lift

Full support is a later and stricter event:

- accepting leg at least `0.90`, released leg at most `0.10`;
- COM and capture point at least the declared margin inside the accepting
  sole;
- continuous support hold before the next policy action may initiate release;
- whole-foot terrain-relative clearance, not ankle or toe-center height;
- exclusive touchdown followed by valid double-support return;
- repeated complete mirrored event sequences, not knee range or contact duty
  alone.

### T3 flat walking

Require repeated bilateral lift/touchdown cycles, reciprocal support-load
tracking, stable forward/lateral/yaw command response, measured foot placement
and non-crossing, bounded torso/height/capture state, no shuffle/drag, and
long-horizon survival. Begin at `0.05 m/s`, then expand one certified bin at a
time.

## Recommended immediate experiment order

1. Persist the nine v3 causal columns through stage boundaries and change the
   declared T0b append to `117/131 -> 119/133`; add fail-closed width and
   mirror tests.
2. Re-run Stage 70 after that interface edit.
3. Start from exact source model 74, reset optimizer/exploration, and run one
   bounded progress-only FSM-v3 update.
4. Reject on interface drift, non-finite state, zero causal progress, timeout,
   unilateral proof, or standing regression. Never seed from a rejected child.
5. If the one-update hypothesis is supported, restart from source for a small
   bounded block and grade adjacent checkpoints on the same deterministic
   manifest.
6. Present only a fully passing exact checkpoint in the manual viewer and a
   SHA-named GIF for user approval.
7. Continue the T0a amplitude ladder to `0.15`; T0b and crouch remain blocked
   until the handoff proof passes.

## Evidence quality and limits

- The strongest sources are peer-reviewed biomechanics/robotics studies and
  official proceedings/journal pages. ArXiv papers are identified as
  preprints where applicable.
- Strong structural findings use multiple independent sources. Exact
  Dropbear thresholds remain project-calibrated engineering gates.
- Human evidence motivates feedback variables and sequencing but cannot prove
  identical optimal control for this mechanism.
- Cassie and other robots differ mechanically. Their successful curricula
  support possibilities, not Dropbear checkpoint promotion.
- No simulator rollout or policy training was launched by this audit.

## Source register

1. Reimann H, Bruijn SM. “The condition for dynamic stability in humans
   walking with feedback control,” 2024.
   [PLOS](https://doi.org/10.1371/journal.pcbi.1011861)
2. Reimann H et al. “Complementary mechanisms for upright balance during
   walking,” 2017. [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC5325219/)
3. Pang MYC, Yang JF. “The initiation of the swing phase in human infant
   stepping,” 2000. [PubMed](https://pubmed.ncbi.nlm.nih.gov/11034628/)
4. Sinkjaer T et al. “Major role for sensory feedback in soleus EMG activity
   in the stance phase of walking,” 2000.
   [Institutional record](https://vbn.aau.dk/en/publications/major-role-for-sensory-feedback-in-soleus-emg-activity-in-the-sta/)
5. af Klint R et al. Load/sensory feedback during human walking, 2009.
   [DOI](https://doi.org/10.1152/jn.91175.2008)
6. Wang Q, Srinivasan M. Step-to-step transition mechanics in human walking,
   2014. [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC4190959/)
7. Aoi S et al. Adaptive bipedal walking through phase reset/reflex control,
   2008. [DOI](https://doi.org/10.1163/156855308X3689785)
8. Aoi S et al. Phase resetting for adaptive biped locomotion, 2012.
   [DOI](https://doi.org/10.1016/j.robot.2011.12.005)
9. Nakanishi J et al. Learning locomotion dynamics/oscillator parameters for a
   biped robot, 2004.
   [PDF](https://www.cs.cmu.edu/~garthz/research/biped/pubs/nakanishi-final-hum04.pdf)
10. Matsubara T et al. Learning CPG-based biped locomotion, 2006.
    [DOI](https://doi.org/10.1016/j.robot.2006.05.012)
11. Manoonpong P et al. Sensor-driven neural locomotion control, 2007.
    [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC1914373/)
12. Dzeladini F et al. Reflex/neuromuscular control of human walking, 2014.
    [Frontiers](https://doi.org/10.3389/fnhum.2014.00371)
13. Yu W, Turk G, Liu CK. “Learning Symmetric and Low-energy Locomotion,”
    2018. [DOI](https://doi.org/10.1145/3197517.3201397)
14. Su Z et al. “Leveraging Symmetry in RL-based Legged Locomotion Control,”
    IROS 2024. [arXiv](https://arxiv.org/abs/2403.17320)
15. Siekmann J et al. “Sim-to-Real Learning of All Common Bipedal Gaits via
    Periodic Reward Composition,” 2020/2021.
    [arXiv](https://arxiv.org/abs/2011.01387)
16. Ciebielski M et al. “Contact-conditioned learning of locomotion policies,”
    2024 preprint. [arXiv](https://arxiv.org/abs/2408.00776)

## Final decision

Keep the staged support-first, symmetry-aware, feedback-coupled design. Do not
repeat the four FSM repairs, add terrain, add knee-lift rewards, or increase
velocity to solve the current deficit. First repair the persistent checkpoint
width contract, then acquire and deterministically prove a real FSM-v3 T0a
child from the immutable model-74 parent.
