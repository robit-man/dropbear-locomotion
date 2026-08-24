# Weight-shift literature quality register

| REF | Evidence type | GRADE | Main use | Primary limitation |
|---|---|---:|---|---|
| REF-014 | Analytic model + reused human data | MODERATE | Cadence-conditioned S2S stability prior | Ideal point-mass model; partial gain mismatch |
| REF-015 | Analytic model + illustrative measures | MODERATE | XCoM/dynamic-margin state | Not a walking controller |
| REF-016 | Human perturbation + EMG, n=10 | MODERATE | Stance-conditioned lateral swing | Small single-speed cohort |
| REF-017 | Human vestibular perturbation, n=9 | MODERATE | Complementary CoP and foot placement | Gait initiation, not long-horizon walking |
| REF-018 | Human pelvis perturbation, n=10 | MODERATE | Direction/speed-aware CoM-velocity control | Small treadmill cohort |
| REF-019 | Analytic robot control + Cassie hardware | HIGH | S2S foothold prior and return maps | Dropbear-specific feasibility unproven |
| REF-020 | RL method + Cassie hardware | MODERATE | Periodic force/velocity objectives | Limited seed/ablation reporting |
| REF-021 | Human belt perturbation, n=13 | MODERATE | Nominal-plus-residual recovery | Limited perturbation family |

## Synthesis confidence

- **High confidence:** do not use static COM containment as the definition of
  walking stability; measure hybrid support and touchdown behavior.
- **High confidence:** next-foot control needs stance-relative body state,
  including velocity.
- **Moderate confidence:** cadence-conditioned gains will outperform one
  universal gain pair.
- **Moderate confidence:** separate within-stance CoP/ankle and next-step
  placement channels improve interpretability and likely robustness.
- **Low confidence for exact values:** human or Cassie numeric gains, delays,
  step widths, and phase timing transfer to Dropbear.
