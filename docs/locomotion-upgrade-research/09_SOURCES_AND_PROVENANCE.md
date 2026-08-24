# 09 — Sources and Provenance

## Provenance

- Research performed: 2026-07-28; push-recovery update completed 2026-08-13
- Source policy: primary papers, official proceedings, and official project pages
- Research scope: humanoid/biped locomotion symmetry, natural gait priors, contact planning, curriculum learning, terrain footholds, and push recovery
- Local evidence scope: repository inspection and live Stage 69 training telemetry

No paper PDFs were copied into this repository as part of this package. Links below point to the primary source. Very recent preprints are explicitly marked and should be treated as directional evidence rather than settled results.

The confidence labels are adapted engineering evidence judgments, not formal clinical GRADE ratings:

- **High:** peer reviewed with direct relevance and multiple supporting results
- **Moderate:** peer reviewed or strong experiments, but limited embodiment/task coverage
- **Low–moderate:** relevant preprint with quantitative experiments but no confirmed peer review
- **Low:** new or weakly validated result used only for future exploration

## Source register

### REF-001

Mayank Mittal, Nikita Rudin, Victor Klemm, Arthur Allshire, and Marco Hutter. “Symmetry Considerations for Learning Task Symmetric Robot Policies.” ICRA 2024.

- Primary link: <https://arxiv.org/html/2403.04359>
- Status: peer reviewed
- Confidence: **High** for augmentation/mirror-loss implementation findings; **Moderate** for direct humanoid transfer
- Used for: mirrored PPO augmentation, initialization caveat, mirror-loss gradient interference
- Limitation: principal hardware demonstration is not a humanoid

### REF-002

Zhi Su et al. “Leveraging Symmetry in RL-based Legged Locomotion Control.” IROS 2024.

- Primary link: <https://arxiv.org/abs/2403.17320>
- Status: peer reviewed
- Confidence: **Moderate-high**
- Used for: strict equivariant/invariant networks versus augmentation, bipedal locomotion relevance
- Limitation: architecture and morphology differ from Dropbear

### REF-003

Buqing Nie et al. “Coordinated Humanoid Robot Locomotion with Symmetry Equivariant Reinforcement Learning Policy.” AAAI 2026.

- Paper: <https://arxiv.org/html/2508.01247>
- Proceedings: <https://ojs.aaai.org/index.php/AAAI/article/view/38918>
- Status: peer reviewed
- Confidence: **High** for structural symmetry on Unitree G1
- Used for: equivariant actor, invariant critic, phase transform, temporal/spatial symmetry metrics
- Reported result: up to 40% tracking-accuracy improvement over evaluated baselines
- Limitation: one principal humanoid platform and task family

### REF-004

Qiyuan Zhang et al. “HiLo: Learning Whole-Body Human-like Locomotion with Motion Tracking Controller.” 2025.

- Primary link: <https://arxiv.org/html/2502.03122>
- Status: preprint at research cutoff
- Confidence: **Low–moderate**
- Used for: open-loop reference plus RL residual, action-delay randomization, distributional value learning
- Limitation: reference and controller details require adaptation to Dropbear’s linkage

### REF-005

“Natural Humanoid Robot Locomotion with Generative Motion Prior.” 2025.

- Primary link: <https://arxiv.org/html/2503.09015>
- Status: preprint
- Confidence: **Low–moderate**
- Used for: frozen online motion generator, joint/keypoint guidance, retargeting losses
- Limitation: generative-prior complexity is unnecessary for the first repair

### REF-006

Bolin Li et al. “Periodic Bipedal Gait Learning Using Reward Composition Based on a Novel Gait Planner for Humanoid Robots.” 2025.

- Primary link: <https://arxiv.org/abs/2506.08416>
- Status: preprint
- Confidence: **Low–moderate**
- Used for: H-LIP-inspired periodic references and reward composition
- Limitation: simplified planner assumptions may not match detailed Dropbear dynamics

### REF-007

Chenxi Han et al. “PRIOR: Perceptive Learning for Humanoid Locomotion with Reference Gait Priors.” 2026.

- Primary link: <https://arxiv.org/html/2603.18979>
- Status: recent preprint
- Confidence: **Low–moderate**
- Used for: minimal parametric gait library, phase/velocity interpolation, gait-aware reward, terrain curriculum
- Reported result: 100% traversal success in the paper’s evaluated full framework
- Limitation: project states intent to open source; independent reproduction was not verified

### REF-008

Ruiqi Yu et al. “SSR: Scaling Surefooted and Symmetric Humanoid Traversal to the Open World.” 2026.

- Paper: <https://arxiv.org/html/2605.30770>
- Official project page: <https://ssr-humanoid.github.io/>
- Status: recent preprint
- Confidence: **Low–moderate**
- Used for: imagined foothold guidance, equivariant latent augmentation, multiple critics, terrain-specific style priors
- Reported results: near-100% success across evaluated training difficulties and either-leg-led traversal
- Limitation: extensive integrated system; ablation transfer to Dropbear is uncertain

### REF-009

Seokju Lee et al. “ADP: Adversarial Dynamics Priors for Physically Grounded Humanoid Locomotion.” 2026.

- Primary link: <https://arxiv.org/html/2607.03454>
- Status: very recent preprint, version 2 dated 2026-07-16
- Confidence: **Low–moderate**
- Used for: temporal dynamics features and push-recovery regularization
- Reported result: 91.4% direction-averaged success versus 73.4% for the evaluated AMP baseline
- Limitation: very recent and not independently reproduced

### REF-010

Tianhu Peng, Lingfan Bao, and Chengxu Zhou. “Gait-Conditioned Reinforcement Learning with Multi-Phase Curriculum for Humanoid Locomotion.” 2025.

- Primary link: <https://arxiv.org/html/2505.20619>
- Status: preprint/repository record at research cutoff
- Confidence: **Low–moderate**
- Used for: reward routing, recurrent phase-conditioned policy, staged gait curriculum, momentum coordination
- Reported ablation: episode length 972.6 with curriculum/routing, 31.26 without curriculum, 11.59 without reward routing
- Limitation: many hand-designed rewards and manually defined gait modes

### REF-011

Michal Ciebielski and Majid Khadiv. “Contact-conditioned Learning of Locomotion Policies.” 2024/2025 revision.

- Primary link: <https://arxiv.org/pdf/2408.00776>
- Status: preprint
- Confidence: **Low–moderate**
- Used for: future contact location/timing as a low-level locomotion goal
- Limitation: behavior cloning from an MPC expert, not the same PPO setup

### REF-012

Valerio Belli et al. “Learning Reusable Hybrid Motion Priors for Humanoid Locomotion from Motion Imitation.” 2026.

- Primary link: <https://arxiv.org/abs/2607.24083>
- Status: preprint submitted 2026-07-27
- Confidence: **Low**
- Full text reviewed: yes, 8 pages; PDF SHA-256 c9202d5704cd8ea16504737f7d9f7c793fa1397f2fe0b0758638a0662180e509
- Used for: long-term reusable latent action/codebook direction and an optional post-recovery motion prior
- Limitation: the recovery test injects synthetic base-velocity changes and mixes fall/get-up/resumption; it does not identify physical impulse, capture-region, or touchdown success

### REF-013

Hendrik Reimann and Sjoerd M. Bruijn. “The condition for dynamic stability in
humans walking with feedback control.” 2023.

- Primary link: <https://doi.org/10.1101/2023.04.18.537405>
- Accessible record: <https://www.researchgate.net/publication/370148957_The_condition_for_dynamic_stability_in_humans_walking_with_feedback_control>
- Status: bioRxiv preprint, not certified by peer review
- Confidence: **Moderate** for the qualitative CoM-position/velocity,
  foot-placement, cadence, and ankle-roll design implications; **Low** for
  direct numerical transfer to Dropbear
- Used for: cadence-conditioned CoM-to-foothold feedback, alternating lateral
  offset, step-to-step return-map metrics, and complementary ankle-roll versus
  foot-placement control
- Limitation: single-link point-mass model with fixed step time, idealized
  placement, no complete collision model, and no closed-linkage robot dynamics

### REF-037

Min Dai and Aaron D. Ames. “Robust Push Recovery on Bipedal Robots: Leveraging Multi-Domain Hybrid Systems with Reduced-Order Model Predictive Control.” 2025.

- Primary link: <https://arxiv.org/abs/2504.18698>
- Status: full-text primary preprint reviewed
- Confidence: **Moderate**
- Used for: joint optimization of foot placement, step timing, and ZMP/ankle authority
- Reported evaluation: Cassie simulation resisted a 130 N sagittal force for 0.5 s and a 300 N lateral force for 0.1 s only when all three recovery authorities were combined
- Limitation: simulation-only Cassie results and a reduced-order model

### REF-038

Lizhi Yang, Blake Werner, Adrian B. Ghansah, and Aaron D. Ames. “Bracing for Impact: A Novel Framework for Humanoid Push Recovery.” 2025.

- Primary link: <https://arxiv.org/abs/2505.11495>
- DOI: <https://doi.org/10.1109/Humanoids65713.2025.11203086>
- Status: accepted at Humanoids 2025; full manuscript reviewed
- Confidence: **Moderate**
- Used for: predicted-state recovery routing, faster recovery cadence, reachable auxiliary contacts, and constrained wrench optimization
- Limitation: much of the advantage uses a reachable wall contact and cannot be assumed on open floor

### REF-039

Yushi Wang, Penghui Chen, Xinyu Han, Feng Wu, and Mingguo Zhao. “Booster Gym: End-to-End Reinforcement Learning Framework for Humanoid Robot Locomotion.” 2025.

- Primary link: <https://arxiv.org/abs/2506.15132>
- Official code: <https://github.com/BoosterRobotics/booster_gym>
- Status: full-text preprint and official implementation reviewed
- Confidence: **Moderate**
- Used for: actor/critic observation separation, actuator/contact randomization, velocity kicks and sustained-force exposure, and practical locomotion reward categories
- Limitation: the ball-impact demonstration has no controlled direction-duration success surface or push-specific causal reward ablation

### REF-040

Daphna Raz, Varun Joshi, Brian R. Umberger, and Necmiye Ozay. “Ankle Exoskeletons May Hinder Standing Balance in the Presence of Delayed Muscle Response.” 2025.

- Primary full text: <https://pmc.ncbi.nlm.nih.gov/articles/PMC12013802/>
- DOI: <https://doi.org/10.1109/TNSRE.2025.3549641>
- Status: peer-reviewed IEEE TNSRE article; final text and complete author manuscript reviewed
- Confidence: **Moderate-high** for viability/switch mathematics; indirect for Dropbear
- Used for: formal backward-reachable-set definition of planted recoverability and the state-dependent no-step boundary
- Limitation: planar one-DOF human ankle model excludes hip, knee, arms, and stepping

### REF-041

Bofan Lyu et al. “ADAPT: Adaptive Disturbance-Aware Policy Transfer for Robust Humanoid Locomotion.” 2026.

- Primary link: <https://arxiv.org/abs/2606.16542>
- Status: recent full-text preprint
- Confidence: **Moderate**
- Used for: generalized-momentum disturbance estimation, normalized residual observations, short history, and direction-balanced physical disturbance evaluation
- Limitation: the filtered momentum observer is delayed for impulses and cannot replace immediate inertial/contact/capture features

### REF-042

Simeon Nedelchev, Ekaterina Chaikovskaia, Egor Davydenko, Eduard Zaliaev, and Roman Gorbachev. “Predictive Style Matching for Robust Humanoid Locomotion.” 2026.

- Primary link: <https://arxiv.org/abs/2606.07083>
- Status: recent full-text preprint
- Confidence: **Low–moderate**
- Used for: history-conditioned and explicitly mirrored style targets that can be reintroduced after safety recovery
- Limitation: push magnitude, duration, base reward weights, and capture metrics are insufficiently specified for direct replication

### REF-043

Zihui Liu. “RecoverFormer: Transformer-Based Humanoid Push Recovery with Contact Affordances.” 2026.

- Primary link: <https://arxiv.org/abs/2604.22911>
- Status: recent full-text preprint
- Confidence: **Very low**
- Used for: hypothesis generation only—history, latent recovery modes, and contact-affordance prediction
- Limitation: internal task/reward contradictions, incomplete reproducibility, no hardware validation, and unexplained headline results; numerical claims and reward design are quarantined

### REF-044

Chiyu Zhang, Jihe Bai, Ziyu Chen, Jie Gao, and Hong Qiao. “Hierarchical Control for Robust Standing Stability and Fall Recovery of Task-Performing Humanoid Robots.” 2025.

- Publisher feature: <https://www.ieee-ras.org/news/hierarchical-control-for-robust-standing-stability-and-fall-recovery-of-task-performing-humanoid-robots/>
- DOI: <https://doi.org/10.1109/TASE.2025.3608186>
- Status: peer-reviewed IEEE T-ASE article; this review was limited to the publisher extended abstract
- Confidence: **Low–moderate**
- Used for: architectural corroboration of a no-step policy, ankle/ZMP-DCM correction, fall prediction, and a separate stepping policy
- Limitation: full numerical reward, switching-threshold, and ablation details were unavailable

### REF-045

Sixu Lin et al. “HWC-Loco: A Hierarchical Whole-Body Control Approach to Robust Humanoid Locomotion.” ICLR 2026.

- Primary link: <https://arxiv.org/abs/2503.00923>
- Conference record: <https://iclr.cc/virtual/2026/poster/10011640>
- Status: accepted conference paper; full text and official code reviewed
- Confidence: **Moderate**
- Used for: independently gated goal/recovery policies, selector, extreme-state exposure, and ZMP-informed recovery
- Limitation: discrete switching and empirical tests do not establish a control-v1 invariant

### REF-046

Zepeng Wang et al. “General Humanoid Whole-Body Control via Pretraining and Fast Adaptation.” 2026.

- Primary link: <https://arxiv.org/abs/2602.11929>
- Status: recent full-text preprint
- Confidence: **Moderate**
- Used for: frozen-base residual adaptation, Parseval/KL ablations, and CoM-aware tracking relaxation
- Limitation: motion-tracking results and local bounds are not catch-step guarantees

### REF-047

Zewei Zhang et al. “Learning Whole-Body Humanoid Locomotion via Motion Generation and Motion Tracking.” IEEE RA-L, accepted 2026.

- Primary link: <https://arxiv.org/abs/2604.17335>
- Status: accepted full manuscript reviewed
- Confidence: **Moderate**
- Used for: generator/tracker separation, frozen-generator fine-tuning, and later terrain references
- Limitation: mapping quality and small corpus; no radial push surface

### REF-048

Buqing Nie et al. “Coordinated Humanoid Robot Locomotion with Symmetry Equivariant Reinforcement Learning Policy.” AAAI 2026.

- Primary link: <https://arxiv.org/abs/2508.01247>
- Status: full-text conference paper reviewed
- Confidence: **Moderate**
- Used for: explicit mirror transforms and optional equivariant adapters after physics proof
- Limitation: exact equivariance is invalid when the physical MDP is asymmetric

### REF-049

Wandong Sun et al. “Learning Humanoid Locomotion with World Model Reconstruction.” 2025.

- Primary link: <https://arxiv.org/abs/2502.16230>
- Status: full-text preprint
- Confidence: **Low–moderate**
- Used for: separate reconstruction objective, gradient cutoff, uncertainty, and fallback
- Limitation: broad unreplicated claims and estimator single-point-of-failure risk

### REF-050

Tairan He et al. “ASAP: Aligning Simulation and Real-World Physics for Learning Agile Humanoid Whole-Body Skills.” 2025.

- Primary link: <https://arxiv.org/abs/2502.01143>
- Official code: <https://github.com/LeCAR-Lab/ASAP>
- Status: full-text preprint and official implementation reviewed
- Confidence: **Moderate**
- Used for: plant-first fidelity and possible paired-data simulator alignment
- Limitation: costly physical data and reduced ankle-only real-data delta model

### REF-051

Yufei Xue et al. “A Unified and General Humanoid Whole-Body Controller for Versatile Locomotion.” 2025.

- Primary link: <https://arxiv.org/abs/2502.03206>
- Status: full-text preprint
- Confidence: **Moderate**
- Used for: task/behavior commands, whole-body arms, intervention-cost masking, and gait parameters
- Limitation: disturbance survival is not a causal foot-capture proof

### REF-052

Qiayuan Liao et al. “BeyondMimic: From Motion Tracking to Versatile Humanoid Control via Guided Diffusion.” 2025.

- Primary link: <https://arxiv.org/abs/2508.08241>
- Status: full-text preprint and supplementary material reviewed
- Confidence: **Moderate**
- Used for: failure-adaptive sampling, mechanical/latency fidelity, and later composition
- Limitation: large system and no controlled radial recovery evaluation

## Human rehabilitation evidence addendum

The 2026-07-31 physical-therapy and motor-relearning review is maintained as a
separate evidence-graded corpus, REF-022 through REF-036:

- synthesis:
  [human rehabilitation to Dropbear curriculum](../../.aiwg/research/reports/2026-07-31-human-rehabilitation-to-dropbear-curriculum.md);
- normative translation:
  [19 — Human-rehabilitation-inspired mobility curriculum](19_HUMAN_REHAB_INSPIRED_MOBILITY_CURRICULUM.md); and
- per-source findings, metadata, and GRADE assessments:
  `.aiwg/research/{findings,sources,quality-assessments}/REF-022..036`.

The addendum covers task-specific practice, graded challenge, feedback and
assistance fading, complete sit-to-stand cycles, perturbation training, arm
strategies, split-belt error augmentation, lower-extremity shaping,
body-weight-supported transfer, and passive-versus-assistive robotic gait
training. Human treatment dosage and clinical thresholds are not robot
hyperparameters.

## Local evidence register

### LOCAL-001 — Asset limits

- Path: `dropbear_walk/isaaclab_asset/dropbear_knee_range_fix.usda`
- Claim: left and right physical knee numeric limits differ

### LOCAL-002 — Observation alias

- Path: `dropbear_walk/mdp/observations.py`
- Symbol: `chirality_corrected_joint_pos_rel`
- Claim: left-knee canonical position uses an absolute-value mapping

### LOCAL-003 — Mirror transform

- Path: `dropbear_walk/mdp/symmetry.py`
- Symbols: `mirror_dropbear_joints`, `compute_symmetric_states`
- Claim: the tensor mirror assumes shared knee-coordinate semantics

### LOCAL-004 — Active symmetry configuration

- Paths: `scripts/train_stage67m_obstacle_catch_recovery.sh`, `dropbear_walk/agents/rsl_rl_ppo_cfg.py`
- Claim: data augmentation, mirror loss, and mirror projection are already active in Stage 69

### LOCAL-005 — Stage 69 telemetry

- Run: `stage69a_three_a100_flat_bilateral_repair`
- Snapshots: iterations 12382 and 12462 on 2026-07-28
- Claim: approximately 98.6% bad-orientation terminations and persistent physical knee asymmetry through the later snapshot

## Citation integrity notes

- Reported numeric results are attributed to the source that reported them.
- Proposed Dropbear thresholds in document 06 are internal engineering choices, not paper results.
- “Latest” means discovered by the research cutoff date, not guaranteed exhaustive coverage.
- Preprint claims should be rechecked for revisions before a major architecture commitment.
