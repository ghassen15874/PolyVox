#!/usr/bin/env python3
"""Decode the persisted, incomplete MOSS-TTS v1.5 token prefix with local tokenizer v2.

This is post-processing of run 004's actual autoregressive rows, not a new generation.
The generation classification remains GENERATION_ABORTED because the official im_end
stop token was not produced within the configured 1000 steps.
"""
from __future__ import annotations

import json
import os
import resource
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[2]
TOKENIZER = PROJECT / 'experiments/moss_m_exp2/models/MOSS-Audio-Tokenizer-v2'
ROWS = ROOT / 'audio_tokens/token_rows.npy'
WAV = ROOT / 'generated_audio.wav'
MIB = 1024 * 1024
stop_monitor = threading.Event()


def atomic_json(path: Path, value: object) -> None:
    fd, tmp = tempfile.mkstemp(prefix='.' + path.name + '.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            json.dump(value, f, ensure_ascii=False, indent=2)
            f.write('\n'); f.flush(); os.fsync(f.fileno())
        os.replace(tmp, path)
        dfd = os.open(path.parent, os.O_DIRECTORY)
        try: os.fsync(dfd)
        finally: os.close(dfd)
    finally:
        Path(tmp).unlink(missing_ok=True)


def snapshot() -> dict:
    mem = {}
    for line in Path('/proc/meminfo').read_text().splitlines():
        k, v = line.split(':', 1); parts = v.split()
        if parts and parts[0].isdigit():
            mem[k + '_MiB'] = round(int(parts[0]) / 1024, 3) if len(parts) > 1 and parts[1] == 'kB' else int(parts[0])
    pressure = {}
    for line in Path('/proc/pressure/memory').read_text().splitlines():
        p = line.split(); pressure[p[0]] = {k: float(v) if k.startswith('avg') else int(v)
                                             for k, v in (x.split('=') for x in p[1:])}
    smaps = {}
    for line in Path('/proc/self/smaps_rollup').read_text().splitlines():
        if line.startswith(('Rss:', 'Pss:', 'Anonymous:', 'Swap:')):
            k, v = line.split(':', 1); smaps[k + '_MiB'] = round(int(v.split()[0]) / 1024, 3)
    gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=name,memory.used,memory.free',
                                   '--format=csv,noheader,nounits'], text=True, timeout=8).strip()
    g = gpu.split(',')
    vm = {}
    for line in Path('/proc/vmstat').read_text().splitlines():
        k, v = line.split()
        if k in ('pswpin', 'pswpout', 'pgfault', 'pgmajfault'):
            vm[k] = int(v)
    return {'timestamp': time.time(), 'meminfo': mem, 'psi': pressure, 'process': smaps, 'vmstat': vm,
            'peak_rss_MiB': round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 3),
            'gpu': {'name': g[0].strip(), 'used_MiB': int(g[1]), 'free_MiB': int(g[2])}}


def monitor() -> None:
    path = ROOT / 'tokenizer_decode_monitor.jsonl'
    while not stop_monitor.wait(1.0):
        try:
            with path.open('a', encoding='utf-8') as f:
                f.write(json.dumps(snapshot(), separators=(',', ':')) + '\n')
                f.flush(); os.fsync(f.fileno())
        except Exception as exc:
            with (ROOT / 'tokenizer_decode.log').open('a', encoding='utf-8') as f:
                f.write('monitor error: ' + repr(exc) + '\n')


def main() -> int:
    started = time.perf_counter()
    result = {'classification': 'GENERATION_ABORTED', 'partial_decode': True,
              'generation_completed': False, 'tokenizer_v2_loaded': False,
              'wav_decoded': False, 'wav_validated': False}
    mon = threading.Thread(target=monitor, name='tokenizer-decode-monitor', daemon=True)
    try:
        if not ROWS.is_file():
            raise FileNotFoundError(ROWS)
        from transformers import AutoModel
        import torch
        import soundfile as sf
        sys.path.insert(0, str(PROJECT / 'experiments/moss_m_exp2/MOSS-TTS'))
        from moss_tts_delay.llama_cpp.delay_state import extract_audio_segments

        rows = np.load(ROWS, allow_pickle=False)
        if rows.ndim != 2 or rows.shape[1] != 33 or rows.shape[0] != 1000:
            raise RuntimeError(f'unexpected persisted row matrix shape: {rows.shape}')
        codes_list = extract_audio_segments(rows[:, 1:])
        if len(codes_list) != 1:
            raise RuntimeError(f'expected one audio segment, found {len(codes_list)}')
        codes = np.asarray(codes_list[0], dtype=np.int64)
        if codes.ndim != 2 or codes.shape[1] != 32 or codes.size == 0:
            raise RuntimeError(f'invalid extracted audio codes shape: {codes.shape}')
        if int(codes.min()) < 0 or int(codes.max()) >= 1024:
            raise RuntimeError(f'audio code outside tokenizer vocabulary: [{codes.min()}, {codes.max()}]')
        fd, tmp = tempfile.mkstemp(prefix='.audio_codes.', suffix='.npy.tmp', dir=ROOT / 'audio_tokens')
        try:
            with os.fdopen(fd, 'wb') as f:
                np.save(f, codes, allow_pickle=False); f.flush(); os.fsync(f.fileno())
            os.replace(tmp, ROOT / 'audio_tokens/audio_codes.npy')
        finally:
            Path(tmp).unlink(missing_ok=True)
        result['audio_codes_shape'] = list(codes.shape)
        result['audio_code_min'] = int(codes.min()); result['audio_code_max'] = int(codes.max())
        result['audio_frames'] = int(codes.shape[0])

        torch.set_num_threads(4)
        mon.start()
        t0 = time.perf_counter()
        model = AutoModel.from_pretrained(str(TOKENIZER), trust_remote_code=True,
                                          torch_dtype='auto', local_files_only=True)
        model.eval()
        result['tokenizer_load_seconds'] = time.perf_counter() - t0
        result['tokenizer_v2_loaded'] = True
        config = model.config
        sr = int(getattr(config, 'sampling_rate', getattr(config, 'sample_rate', 0)))
        channels = int(getattr(config, 'number_channels', 0))
        if sr <= 0 or channels != 2 or int(getattr(config, 'num_quantizers', 32)) not in (32,):
            raise RuntimeError(f'unexpected tokenizer config: sample_rate={sr}, channels={channels}')
        codes_tensor = torch.from_numpy(codes.T.copy()).long().unsqueeze(1).contiguous()
        with torch.no_grad():
            t0 = time.perf_counter()
            decoded = model.decode(codes_tensor, return_dict=True, chunk_duration=8)
            result['decode_seconds'] = time.perf_counter() - t0
            waveform = decoded.audio.squeeze(0).detach().cpu().float().numpy()
        if waveform.ndim != 2 or waveform.shape[0] != channels:
            raise RuntimeError(f'unexpected decoder waveform shape: {waveform.shape}')
        waveform = waveform.T.astype(np.float32, copy=False)
        if not np.isfinite(waveform).all():
            raise RuntimeError('decoded waveform contains NaN or Inf')
        rms = float(np.sqrt(np.mean(waveform.astype(np.float64) ** 2)))
        peak = float(np.max(np.abs(waveform)))
        if rms <= 1e-6 or peak <= 1e-6:
            raise RuntimeError(f'decoded waveform is silent: rms={rms}, peak={peak}')
        result.update({'wav_decoded': True, 'sample_rate_hz': sr, 'channels': channels,
                       'samples': int(waveform.shape[0]), 'duration_seconds': float(waveform.shape[0] / sr),
                       'rms': rms, 'peak': peak,
                       'clipped_fraction': float(np.mean(np.abs(waveform) >= 0.999))})
        fd, tmp = tempfile.mkstemp(prefix='.generated_audio.', suffix='.wav.tmp', dir=ROOT)
        os.close(fd)
        try:
            sf.write(tmp, waveform, sr, format='WAV', subtype='FLOAT')
            with open(tmp, 'rb') as f: os.fsync(f.fileno())
            os.replace(tmp, WAV)
            dfd = os.open(ROOT, os.O_DIRECTORY)
            try: os.fsync(dfd)
            finally: os.close(dfd)
        finally:
            Path(tmp).unlink(missing_ok=True)
        reread, reread_sr = sf.read(WAV, dtype='float32', always_2d=True)
        if int(reread_sr) != sr or reread.shape[1] != channels or not np.isfinite(reread).all():
            raise RuntimeError('WAV read-back metadata or finite-sample validation failed')
        read_rms = float(np.sqrt(np.mean(reread.astype(np.float64) ** 2)))
        if read_rms <= 1e-6:
            raise RuntimeError('WAV read-back is silent')
        result.update({'wav_validated': True, 'wav_path': str(WAV), 'wav_bytes': WAV.stat().st_size,
                       'wav_sha256': __import__('hashlib').sha256(WAV.read_bytes()).hexdigest(),
                       'readback_shape': list(reread.shape), 'readback_sample_rate_hz': int(reread_sr),
                       'readback_rms': read_rms})
    except BaseException as exc:
        result['error'] = ''.join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        with (ROOT / 'tokenizer_decode.log').open('a', encoding='utf-8') as f:
            f.write(result['error'] + '\n')
    finally:
        stop_monitor.set()
        if mon.is_alive(): mon.join(10)
        try:
            if 'model' in locals(): del model
            if 'decoded' in locals(): del decoded
            if 'codes_tensor' in locals(): del codes_tensor
            if 'waveform' in locals(): del waveform
            if 'rows' in locals(): del rows
            if 'codes' in locals(): del codes
            import gc
            gc.collect()
            if 'torch' in locals() and torch.cuda.is_available(): torch.cuda.empty_cache()
        except Exception:
            pass
        result['elapsed_seconds'] = time.perf_counter() - started
        result['final_system'] = snapshot()
        monitor_path = ROOT / 'tokenizer_decode_monitor.jsonl'
        if monitor_path.exists():
            samples = [json.loads(x) for x in monitor_path.read_text().splitlines() if x]
            if samples:
                result['monitor_samples'] = len(samples)
                result['peak_rss_MiB'] = max(x['peak_rss_MiB'] for x in samples)
                result['peak_pss_MiB'] = max(x['process'].get('Pss_MiB', 0) for x in samples)
                result['peak_gpu_used_MiB'] = max(x['gpu']['used_MiB'] for x in samples)
                result['minimum_MemAvailable_MiB'] = min(x['meminfo']['MemAvailable_MiB'] for x in samples)
                result['maximum_PSI_full_avg10_percent'] = max(x['psi']['full']['avg10'] for x in samples)
                result['maximum_swap_used_MiB'] = max(x['meminfo']['SwapTotal_MiB']-x['meminfo']['SwapFree_MiB'] for x in samples)
        atomic_json(ROOT / 'tokenizer_decode_metrics.json', result)
        atomic_json(ROOT / 'audio_validation.json', {
            'valid': bool(result.get('wav_validated')), 'partial_audio': True,
            'generation_completed': False, 'classification': 'GENERATION_ABORTED',
            'wav_path': result.get('wav_path'), 'sample_rate_hz': result.get('sample_rate_hz'),
            'channels': result.get('channels'), 'samples': result.get('samples'),
            'duration_seconds': result.get('duration_seconds'), 'rms': result.get('rms'),
            'peak': result.get('peak'), 'clipped_fraction': result.get('clipped_fraction'),
            'wav_bytes': result.get('wav_bytes'), 'wav_sha256': result.get('wav_sha256'),
            'error': result.get('error')})
        metrics_path = ROOT / 'generation_metrics.json'
        metrics = json.loads(metrics_path.read_text())
        metrics.update({'tokenizer_v2_loaded': result.get('tokenizer_v2_loaded', False),
                        'tokenizer_decode_success': result.get('wav_decoded', False),
                        'wav_decoded': result.get('wav_decoded', False),
                        'wav_validated': result.get('wav_validated', False),
                        'wav_partial': True, 'wav_path': result.get('wav_path'),
                        'sample_rate_hz': result.get('sample_rate_hz'),
                        'audio_duration_seconds': result.get('duration_seconds'),
                        'audio_rms': result.get('rms'), 'audio_peak': result.get('peak'),
                        'tokenizer_decode_seconds': result.get('decode_seconds'),
                        'tokenizer_decode_error': result.get('error')})
        atomic_json(metrics_path, metrics)
        metadata_path = ROOT / 'generation_metadata.json'
        metadata = json.loads(metadata_path.read_text())
        metadata.update({'classification': 'GENERATION_ABORTED', 'generation_completed': False,
                         'partial_wav': bool(result.get('wav_validated')),
                         'wav_path': result.get('wav_path'), 'audio_validation': result})
        atomic_json(metadata_path, metadata)
        report = [
            '# MOSS-TTS v1.5 — Generation Run 004', '',
            '**Classification: `GENERATION_ABORTED`**', '',
            'The model generated 1000 genuine autoregressive 33-channel rows using the FP32 text head and all 32 audio heads. It did not emit the official `<|im_end|>` stop token before the configured 1000-step limit. The sequence therefore remains incomplete.', '',
            f"- Prompt: {metadata.get('prompt_text')}",
            f"- Completed autoregressive steps: {metrics.get('completed_steps')}",
            f"- Valid audio token IDs persisted: {metrics.get('audio_token_ids_count')}",
            f"- All 32 audio heads used: {metrics.get('all_32_audio_heads_used')}",
            f"- FP32 text projection every step: {metrics.get('fp32_text_projection_every_step')}",
            f"- Official end token observed: {metrics.get('generation_ended_with_im_end')}",
            f"- Tokenizer v2 loaded and decoded partial token prefix: {result.get('wav_decoded', False)}",
            f"- Partial WAV validated: {result.get('wav_validated', False)}",
            f"- Partial WAV path: `{result.get('wav_path')}`",
            f"- Sample rate / channels: {result.get('sample_rate_hz')} Hz / {result.get('channels')}",
            f"- Partial WAV duration: {result.get('duration_seconds')} s",
            f"- RMS / peak: {result.get('rms')} / {result.get('peak')}", '',
            'The WAV contains only the complete audio frames recoverable from the persisted prefix. It is a real tokenizer-v2 decode of generated MOSS tokens, but it is explicitly partial and is not classified as a completed generation.', '',
            'Swap, PSI, MemAvailable and GPU telemetry remained diagnostic only; no swap activity threshold stopped the generation.', '',
        ]
        (ROOT / 'generation_report.md').write_text('\n'.join(report), encoding='utf-8')
        with (ROOT / 'generation.log').open('a', encoding='utf-8') as f:
            f.write('\nPartial tokenizer-v2 decode: ' + json.dumps(result, ensure_ascii=False) + '\n')
    return 0 if result.get('wav_validated') else 1


if __name__ == '__main__':
    raise SystemExit(main())
