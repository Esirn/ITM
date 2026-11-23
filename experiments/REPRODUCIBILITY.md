# Reproduce from the project root

Use the itm environment (Python 3.10) and the local frozen artifacts. Scripts read workspace-relative plans, preserve old predictions and write derived outputs under experiments/results and experiments/figures. See results/provenance.json for hashes of the archived source tables/manifests. RQ2 records retain source, donor, checkpoint seed, sampling seed and addressed noise ID.

~~~bash
conda activate itm
export PYTHONPATH=src:scripts:experiments/scripts
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MPLCONFIGDIR=/tmp/itm-fig
python experiments/scripts/tables.py
python experiments/scripts/rq2.py
python experiments/scripts/candidate_screen.py
python -m pytest -q experiments/metrics/test_device.py tests/test_physical_time.py tests/test_imu_observation_metrics_20261103_v3.py
python experiments/scripts/device_import.py calibrated_head.npz metadata.json
python experiments/scripts/study_stats.py actual-export.jsonl
~~~

The calibrated NPZ requires time_s[T], world_linear_acceleration_m_s2[T,3], segment_to_world[T,3,3]. Metadata requires device, session, mount_calibration_id, clock_alignment_id, world_frame, raw_file_sha256, gravity_removed=true, rotation_direction=segment_to_world and acceleration_units=m/s^2. Obtain these from the retained real recording and validated adapter. Raw WT Euler angles and earbud acceleration require device-specific calibration. See ../docs/itm_rework/REAL_DEVICE_PLAN_AIRPODS_WT901_20261105.md.

~~~bash
export CUDA_VISIBLE_DEVICES=GPU-43c2f925-db05-c655-bb46-25196d0627d6
python -m uvicorn study_app:app --host 127.0.0.1 --port 8011
~~~

Open localhost:8011 on the server or use an SSH local port forward. Use one worker. Study mode compares three condition masks of the same frozen ControlNet-style checkpoint at fixed duration and two seeds. The historical MDM Text-only baseline is a separate model. Browser import uses one JSON object containing the NPZ arrays as lists and metadata frame=model_world, rotation_direction, gravity_removed, acceleration_units, mount_calibration_id and clock_alignment_id. The study runner expects a calibrated contiguous 20 Hz grid with 40–196 samples; preserve original sampling times in the capture archive. Match the frame count across conditions. The application keeps browser events until export; raw participant recordings and captions should use an approved private storage path. After deployment verify all three conditions with a real calibrated trial before collecting research data.

~~~bash
python experiments/scripts/smoke_authoring.py
python experiments/scripts/controlled_amplitude.py
~~~

The smoke test generates actual seeded candidates from a synthetic validation recording. The amplitude probe requires a fresh output directory and deliberately refuses to overwrite its old execution; choose a new version/path and review source identities for a replication. The desktop pilot, candidate screen and timing diagnostic are development results. All timing statistics for participants require human data.

The timing pilot uses the same server and PYTHONPATH. Run python experiments/scripts/timing_robustness.py with a fresh versioned output directory. It compares clean, 150 ms delay with edge hold, deterministic 10% interior frame deletion with interpolation, and 10 Hz decimation with anti-alias filtering on acceleration and SLERP restoration of rotations. Score against both clean and supplied measurements.

The 18 design slots in configs/study_assignment_slots.csv were generated with python experiments/scripts/assign_trials.py. The slots are scheduling templates. The actual recruitment target depends on the pilot and planned primary contrast. Pilot questionnaire, task cards and the empty Table 6 template are under configs/.
