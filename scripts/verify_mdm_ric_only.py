#!/usr/bin/env python3
"""One bounded GPU replay of historical Text-only using the RIC-only loader."""
import argparse
import fcntl
import os
from pathlib import Path
import time
from types import SimpleNamespace
import numpy as np
from itm.models.mdm_correction import ROOT, read, verify, artifact, array_sha
from run_expanded_canonical_training import write


def execute(plan_path, output):
    if output.exists(): raise FileExistsError(output)
    plan = read(plan_path); output.mkdir(parents=True); start = time.monotonic()
    os.environ['CUDA_VISIBLE_DEVICES'] = plan['preferred_gpu_uuid']
    import torch
    from itm_contended_gpu_preflight import preflight_gpu
    from mdm_ric_only_runtime import load_ric_model
    from run_publication_head_ablation import same_zero_bias_training
    from run_mdm_correction_worker import batch_inputs
    from itm.models.mdm_imu_control import make_text_imu_guidance_model
    from itm.models.mdm_sampling import sample_addressed_ddpm

    class Guard:
        calls = 0
        def check(self):
            if time.monotonic()-start > 300: raise TimeoutError('RIC historical replay deadline')
            if torch.cuda.is_initialized() and torch.cuda.max_memory_allocated() > 8*1024**3: raise MemoryError('RIC replay cap')
        def before_denoise(self, *args):
            self.calls += 1; self.check()
            if self.calls > 1000: raise RuntimeError('RIC replay call budget')
        def ensure_finite(self, value, stage):
            if isinstance(value, dict):
                for item in value.values(): self.ensure_finite(item, stage)
            elif torch.is_tensor(value) and not torch.isfinite(value).all(): raise FloatingPointError(stage)

    guard = Guard()
    try:
        for item in plan['expected_artifacts']: verify(item)
        with (Path('/tmp')/('itm-b0-'+plan['preferred_gpu_uuid']+'.lock')).open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            preflight_gpu(plan['preferred_gpu_uuid'], evidence_dir=output/'preflight', check=guard.check)
            torch.set_num_threads(2); torch.cuda.set_device(0); torch.cuda.reset_peak_memory_stats()
            torch.set_float32_matmul_precision('highest'); torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False; torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
            torch.manual_seed(20261012)
            dataset = read(verify(plan['dataset'])); records = {r['motion_id']: r for r in dataset['records']}
            mid = plan['ric_guard_reference']['motion_id']; record = records[mid]
            mean, std = [np.load(verify(dataset[key])).astype(np.float32) for key in ('motion_mean', 'motion_std')]
            initial = torch.load(verify(plan['seeds'][0]['initial']), map_location='cpu', weights_only=True)
            initial = dict(initial, control_config=dict(plan['control_config'], reference_mode='none'))
            values = load_ric_model(SimpleNamespace(common=plan['common'], mean=mean, std=std), initial, 'cuda:0')
            model, diffusion, controlled, encoder, original, handles, backbone = values
            same_zero_bias_training(model)
            frozen = {name: array_sha(parameter) for name, parameter in model.named_parameters() if not parameter.requires_grad}
            historical = read(verify(plan['ric_guard_reference']['initialization']))['frozen_parameter_hashes']
            assert frozen == historical
            model.eval()
            for parameter in model.parameters(): parameter.requires_grad_(False)
            cache = None; ordered = sorted(records)
            with torch.inference_mode():
                for offset in range(0, len(ordered), 64):
                    ids = ordered[offset:offset+64]; embedding = model.encode_text([records[i]['text'] for i in ids])
                    if mid in ids: cache = embedding[:, ids.index(mid):ids.index(mid)+1].clone()
            with np.load(verify(record['input'])) as z:
                item = {key: z[key].copy() for key in ('motion', 'imu', 'reference', 'timestamps')}
            item.update(text=record['text'], sensor_mask=np.array([False, False, False, False, True, False]))
            item['motion'] = np.zeros_like(item['motion'])
            _, y = batch_inputs([item], [dict(text_present=True, imu_present=False)], 'cuda:0')
            y['text_embed'] = cache; y['imu_control'] = torch.zeros((1, record['frames'], 512), device='cuda:0')
            y['imu_control_mode'] = 'none'; y.pop('imu_reference')
            y.update(text_scale=2.5, imu_scale=1., joint_scale=1., backbone_bypass=torch.zeros(1, dtype=torch.bool, device='cuda:0'))
            guided = make_text_imu_guidance_model(model, mode='factorized', branch_execution='batched', bypass_encoder=original); guided.eval()
            generated, random = sample_addressed_ddpm(guided, diffusion, y=y, lengths=y['lengths'], case_ids=['publication-head-val-'+mid],
                sample_seed=20261112, backbone_id=plan['common']['backbone']['sha256'], run_guard=guard)
            decoded = backbone.decode_motion(generated)
            reference = plan['ric_guard_reference']['row']
            with np.load(verify(reference['source'])) as z:
                feature_error = float(np.abs(generated.cpu().numpy()-z['normalized_humanml263']).max())
                motion_error = float(np.abs(decoded.cpu().numpy()-z['motion']).max())
            assert feature_error <= 2e-5 and motion_error <= 2e-5
            assert random[0]['random_plan_id'] == reference['random_plans'][0]['random_plan_id']
            assert guard.calls == 1000 and model.rot2xyz.calls == 0
            path = output/'historical_text_replay.npz'
            np.savez_compressed(path, normalized_humanml263=generated.cpu().numpy(), motion=decoded.cpu().numpy())
            write(output/'receipt.json', dict(status='passed', plan=artifact(plan_path), historical_source=reference['source'],
                replay=artifact(path), motion_id=mid, frozen_parameter_hashes_identical=True, frozen_tensors=len(frozen),
                feature_max_abs=feature_error, motion_max_abs_m=motion_error, tolerance=2e-5, random_plan_identical=True,
                SMPL_calls=0, Rotation2xyz_fails_if_called=True, decoder='unchanged MDMBackbone.recover_from_ric HumanML263',
                sampling_denoiser_calls=1000, training_updates=0, elapsed_seconds=time.monotonic()-start,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(), old_runtime_sources_edited=False))
    except BaseException as error:
        write(output/'receipt.json', dict(status='failed', failure=dict(type=type(error).__name__, message=str(error)), elapsed_seconds=time.monotonic()-start))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--plan', type=Path, required=True); parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); execute(args.plan.resolve(), args.output.resolve())
