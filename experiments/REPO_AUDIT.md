# ITeM evaluation inventory, 20 November 2026

The operational entry points are under scripts/, frozen plans and method decisions under docs/itm_rework/protocol/, model weights and runs under outputs/itm_rework/method/, and review assets under outputs/itm_rework/analysis/. The root README documents the earlier prototype. environment.yml and the itm Python environment provide the dependencies.

| Experiment | Verified implementation or evidence | Execution decision |
|---|---|---|
| Generation | publication-test-direct-results-20261023-v2 includes MDM, absolute adapter, ControlNet adaptation and deterministic Text+IMU / IMU-only. Test manifest contains 512 sources; formal admission false and caption review pending. MotionLab and IMUPoser have separate pipelines. | Reuse population FID and draw/seed aggregates. IMUPoser reconstruction has its own output-space comparison. |
| Multiple candidates | publication-multimodality-20261019-v1 contains 32 fixed validation conditions, 10 draws, full-body embedding distances and root-relative unobserved joint spread. | Reuse K=10. Useful candidate rate needs independently specified quality, semantics and distinctness criteria. |
| Complementarity | Fixed-IMU clap/wave/T-pose experiments, condition disabling, same-duration head-IMU replacement, partial-conflict two-sentence experiment. | Re-evaluate paired accelerations and timing against the supplied donor. Mismatches can alter compatibility and are not controlled changes in speed alone. |
| Placement | Head, bilateral wrists and head+wrists in publication-sensor-results-20261020-v1; later TransPose-like forearm and leg placements separately. | Isolated left-wrist trained arm needs a budget-matched run. Test-time masking answers a different question. |
| Ablations | Temporal versus framewise and layerwise versus final-only injection, trained weights and frozen comparisons; condition dropout supports same-model inference comparisons. | No standalone diversity module identified. Report stochastic sampler separately. |
| Robustness | Completed clean/noise/rotation bias/middle gap validation matrix. Time shifts, random isolated packet loss and sample-rate change need separately defined inputs/evaluation. | Reuse completed population; subject generalization needs subject identities and a new split. |
| Real devices | AirPods and WT901WiFi inventory, calibration and capture plan. Legacy demo GenerateRequest takes stored sample IDs/scales/seeds. | Calibrated wearable recording and generation from a fresh recording need end-to-end acceptance. |
| User and professional studies | Existing brief/assignment templates and TOCHI design. | Research team conducts pilot, consent and recruitment. No participant outcomes in evidence. |

Model inputs contain a mask and timestamps, world linear acceleration and a rotation matrix per slot. Angular velocity can be derived from successive rotations for sensor checks. Frozen MDM/CLIP, learned temporal IMU encoding and residual injections are implemented in src/itm/models/. The November feedback candidates use frozen ControlNet weights and a calibrated measurement operator. Current translation consistency conditions on the supplied rotation. An independent generated segment orientation is required for rotation and angular-velocity claims.

Training normalization and 1280/157 source splits are documented in the frozen input plans. Source isolation does not establish participant isolation or exclusion from backbone pretraining. See ../docs/itm_rework/protocol/TEST_MAIN_FINAL_AND_DIRECT_BASELINES_20261023.md and ../docs/itm_rework/REAL_DEVICE_PLAN_AIRPODS_WT901_20261105.md.

## Implementation following the audit

The local pilot and API were added in study.html and scripts/study_app.py. Four synthetic smoke generations and eight controlled-amplitude generations ran through the actual model. The device validator accepts calibrated head data. A first real packet/recording, montage-specific extrinsics and pilot sessions remain outstanding.
