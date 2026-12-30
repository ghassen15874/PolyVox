#!/home/kali/.pyshare/environments/drama3-airllm/bin/python
"""Guarded first real MOSS-TTS v1.5 autoregressive generation."""
from __future__ import annotations

import ctypes
import gc
import hashlib
import json
import logging
import os
import platform
import resource
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import uuid
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT = Path('/home/kali/Desktop/Drama3-AirLLM')
EXP2 = PROJECT / 'experiments/moss_m_exp2'
EXP3G = PROJECT / 'experiments/moss_m_exp3g'
RUN = EXP3G / 'generation_run_005'
PYTHON = Path('/home/kali/.pyshare/environments/drama3-airllm/bin/python')
GGUF = EXP2 / 'weights_v15/MOSS_TTS_v15_backbone_q4km.gguf'
BRIDGE = EXP2 / 'bridge/libbackbone_bridge.so'
EXTRACTED = EXP2 / 'weights_v15/extracted'
HEAD_DIR = EXTRACTED / 'lm_heads'
EMBED_DIR = EXTRACTED / 'embeddings'
TEXT_HEAD = HEAD_DIR / 'lm_head_text.npy'
TOKENIZER_V2 = EXP2 / 'models/MOSS-Audio-Tokenizer-v2'
MOSS_MODEL = EXP2 / 'models/MOSS-TTS-v1.5'
MIB = 1024 * 1024
MIN_START_MIB = 5120.0
MIN_ABORT_MIB = 3072.0
PSI_LIMIT = 8.0
PSI_SUSTAIN_S = 5.0
SWAP_LIMIT_MIB_10S = 128.0
SAMPLE_S = 0.5
RECOVERY_S = 5.0
MAX_NEW_TOKENS = 1000
SEED = 20261211
FIXTURES = PROJECT / 'experiments/moss_m_exp3b/fixtures'
FIXTURE_ID = 'tunisian_ar'
TEXT = 'عسلامة، شنوة أحوالك؟ نحبك تحكيلي بالتونسي على نهار عادي في صفاقس وكيفاش الواحد ينظم وقتو.'
LANGUAGE = 'Tunisian Arabic'
EXPECTED = {
    'backbone': '4a80b1274ef2091046922c2f418de0adc9a032cff81dce2dcbd1534d8d1aabad',
    'bridge': 'ef5daae495b109a4000b40784665b15bc7a0a65c379f6244ee01799a173407b2',
    'text_head': '8aa716de6349980b0a550933afe5539ad24c1e17767760757aec0f7e702b4166',
}
STATUS = 'PREFLIGHT_FAILED'
CURRENT_STEP: dict[str, Any] | None = None
SAMPLER: 'GuardSampler | None' = None
LOG = logging.getLogger('moss_generation')


def stamp() -> dict[str, Any]:
    return {'unix': time.time(), 'utc': datetime.now(timezone.utc).isoformat(),
            'local': datetime.now().astimezone().isoformat()}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * MIB), b''):
            h.update(block)
    return h.hexdigest()


def atomic_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix='.' + path.name + '.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(name, path)
        fsync_dir(path.parent)
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise


def atomic_json(path: Path, value: Any) -> None:
    atomic_bytes(path, (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode())


def fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def append_jsonl(path: Path, value: Any) -> None:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode() + b'\n'
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        view = memoryview(payload)
        while view:
            n = os.write(fd, view)
            if n <= 0:
                raise OSError('short write to durable JSONL')
            view = view[n:]
        os.fsync(fd)
    finally:
        os.close(fd)


def meminfo() -> dict[str, float]:
    out = {}
    for line in Path('/proc/meminfo').read_text().splitlines():
        key, raw = line.split(':', 1)
        parts = raw.split()
        if parts and parts[0].isdigit():
            out[key + ('_MiB' if len(parts) > 1 and parts[1] == 'kB' else '')] = (
                round(int(parts[0]) / 1024, 4) if len(parts) > 1 and parts[1] == 'kB' else float(parts[0]))
    return out


def vmstat() -> dict[str, int]:
    wanted = {'pswpin', 'pswpout', 'pgfault', 'pgmajfault', 'pgscan_kswapd', 'pgscan_direct',
              'pgsteal_kswapd', 'pgsteal_direct', 'allocstall', 'compact_stall', 'compact_success',
              'compact_fail', 'workingset_refault'}
    return {a[0]: int(a[1]) for line in Path('/proc/vmstat').read_text().splitlines()
            if len(a := line.split()) == 2 and a[0] in wanted}


def psi() -> dict[str, Any]:
    out = {}
    for line in Path('/proc/pressure/memory').read_text().splitlines():
        parts = line.split()
        out[parts[0]] = {k: float(v) if k.startswith('avg') else int(v)
                         for k, v in (x.split('=', 1) for x in parts[1:])}
    for kind in ('some', 'full'):
        if any(k not in out.get(kind, {}) for k in ('avg10', 'avg60', 'avg300', 'total')):
            raise RuntimeError('incomplete PSI sample')
    return out


def gpu() -> dict[str, Any]:
    p = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu',
                        '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=8)
    if p.returncode:
        raise RuntimeError('nvidia-smi failed: ' + p.stderr.strip())
    rows = [[x.strip() for x in line.split(',')] for line in p.stdout.strip().splitlines()]
    if len(rows) != 1:
        raise RuntimeError(f'expected one GPU, got {len(rows)}')
    a = rows[0]
    return {'name': a[0], 'total_MiB': int(a[1]), 'used_MiB': int(a[2]),
            'free_MiB': int(a[3]), 'utilization_percent': int(a[4])}


def process_metrics() -> dict[str, Any]:
    stat = Path('/proc/self/stat').read_text().split()
    status = {}
    for line in Path('/proc/self/status').read_text().splitlines():
        if line.startswith(('VmRSS:', 'VmHWM:', 'VmSize:', 'Threads:')):
            k, v = line.split(':', 1)
            status[k] = v.strip()
    smaps = {}
    for line in Path('/proc/self/smaps_rollup').read_text().splitlines():
        if line.startswith(('Rss:', 'Pss:', 'Pss_Anon:', 'Pss_File:', 'Anonymous:', 'Swap:',
                            'Private_Clean:', 'Private_Dirty:')):
            k, v = line.split(':', 1)
            smaps[k] = round(int(v.split()[0]) / 1024, 3)
    io = {}
    for line in Path('/proc/self/io').read_text().splitlines():
        k, v = line.split(':', 1)
        io[k] = int(v.strip())
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return {'status': status, 'smaps_rollup_MiB': smaps,
            'minor_faults': int(stat[9]), 'major_faults': int(stat[11]), 'io': io,
            'getrusage': {'user_s': usage.ru_utime, 'system_s': usage.ru_stime,
                          'maxrss_platform_units': usage.ru_maxrss}}


def snapshot(label: str) -> dict[str, Any]:
    return {'label': label, 'time': stamp(), 'monotonic': time.monotonic(),
            'meminfo': meminfo(), 'vmstat': vmstat(), 'psi': psi(),
            'process': process_metrics(), 'gpu': gpu()}


class GuardSampler:
    def __init__(self):
        self.stop_event = threading.Event()
        self.trigger = threading.Event()
        self.errors: list[str] = []
        self.reasons: list[str] = []
        self.latest: dict[str, Any] | None = None
        self.rows = 0
        self.started = time.monotonic()
        self.psi_since: float | None = None
        self.last_vm = vmstat()
        self.swap_window: deque[tuple[float, float, float]] = deque()
        self.thread = threading.Thread(target=self._run, name='moss-psi-guard', daemon=True)

    def start(self) -> None:
        self.thread.start()

    def _abort(self, exc: BaseException, name: str, threshold: Any, measurements: Any) -> None:
        if self.trigger.is_set():
            return
        self.reasons.append(f'{name}: {exc}')
        self.trigger.set()
        try:
            atomic_json(RUN / 'abort.json', {
                'schema_version': 1, 'run_id': RUN.name, 'exception_type': type(exc).__name__,
                'exception_message': str(exc), 'exact_exception': ''.join(traceback.format_exception_only(type(exc), exc)).strip(),
                'guard_name': name, 'guard_reason': str(exc), 'guard_threshold': threshold,
                'observed_guard_measurements': measurements, 'wall_clock_timestamp': stamp(),
                'monotonic_timestamp': time.monotonic(), 'last_successful_step': getattr(self, 'completed_steps', 0) - 1,
                'currently_executing': CURRENT_STEP, 'latest_sampler_observation': self.latest})
        except BaseException as write_exc:
            self.errors.append('abort persistence failed: ' + repr(write_exc))

    def _run(self) -> None:
        due = time.monotonic()
        try:
            while not self.stop_event.is_set():
                if self.stop_event.wait(max(0, due - time.monotonic())):
                    break
                now = time.monotonic()
                m, v, p = meminfo(), vmstat(), psi()
                page_mib = os.sysconf('SC_PAGE_SIZE') / MIB
                swap_in = max(0, v.get('pswpin', 0) - self.last_vm.get('pswpin', 0)) * page_mib
                swap_out = max(0, v.get('pswpout', 0) - self.last_vm.get('pswpout', 0)) * page_mib
                self.swap_window.append((now, swap_in, swap_out))
                while self.swap_window and now - self.swap_window[0][0] > 10:
                    self.swap_window.popleft()
                win_in = sum(x[1] for x in self.swap_window)
                win_out = sum(x[2] for x in self.swap_window)
                row = {'time': stamp(), 'elapsed_s': round(now - self.started, 3), 'meminfo': m,
                       'vmstat': v, 'psi': p,
                       'swap_delta_since_previous_sample_MiB': {'in': round(swap_in, 4), 'out': round(swap_out, 4)},
                       'swap_rolling_10s_MiB': {'in': round(win_in, 4), 'out': round(win_out, 4)},
                       'process': process_metrics(), 'gpu': gpu()}
                self.latest = row
                append_jsonl(RUN / 'memory_psi_monitor.jsonl', row)
                self.rows += 1
                self.last_vm = v
                if m.get('MemAvailable_MiB', 0) < MIN_ABORT_MIB:
                    self._abort(MemoryError(f'MemAvailable below {MIN_ABORT_MIB} MiB'), 'MemAvailable_MiB',
                                {'minimum_MiB': MIN_ABORT_MIB}, {'MemAvailable_MiB': m.get('MemAvailable_MiB')})
                    break
                full = p['full']['avg10']
                if full >= PSI_LIMIT:
                    if self.psi_since is None:
                        self.psi_since = now
                    elif now - self.psi_since >= PSI_SUSTAIN_S:
                        self._abort(MemoryError(f'PSI full avg10 {full}% sustained {now-self.psi_since:.3f}s'),
                                    'memory_psi_full_avg10', {'minimum_percent': PSI_LIMIT, 'sustained_seconds': PSI_SUSTAIN_S},
                                    {'psi_full_avg10_percent': full, 'MemAvailable_MiB': m.get('MemAvailable_MiB')})
                        break
                else:
                    self.psi_since = None
                if win_in + win_out >= SWAP_LIMIT_MIB_10S:
                    self._abort(MemoryError(f'rolling 10s swap-in+out {win_in+win_out:.3f} MiB'),
                                'rolling_swap_10s', {'maximum_in_plus_out_MiB': SWAP_LIMIT_MIB_10S},
                                {'swap_in_MiB': win_in, 'swap_out_MiB': win_out})
                    break
                due = max(due + SAMPLE_S, now + 0.001)
        except BaseException as exc:
            self.errors.append(type(exc).__name__ + ': ' + str(exc))
            self._abort(exc, 'sampler_failure', {'sampler_must_remain_healthy': True}, {'errors': self.errors})

    def check(self) -> None:
        if self.errors or self.trigger.is_set():
            raise RuntimeError('; '.join(self.errors + self.reasons) or 'guard triggered')

    def stop(self) -> None:
        self.stop_event.set()
        self.thread.join(10)
        if self.thread.is_alive():
            self._abort(RuntimeError('sampler failed to stop'), 'sampler_shutdown_timeout', {'join_timeout_s': 10}, {})


def check_integrity() -> dict[str, Any]:
    before = json.loads((EXP3G / 'integrity_before.json').read_text())
    groups: dict[str, Any] = {}
    for group in ('mexp3e_evidence', 'mexp3f_evidence', 'mexp3b_fixtures_reports_and_results'):
        groups[group] = {}
        for rel, expected in before[group].items():
            path = PROJECT / rel
            actual = sha256_file(path)
            groups[group][rel] = {'sha256_before': expected['sha256'], 'sha256_after': actual,
                                  'unchanged': actual == expected['sha256']}
    protected = {}
    baseline_by_path = {row['path']: row for row in before['protected_assets'].values()}
    for name, rel in {
        'text_head': 'experiments/moss_m_exp2/weights_v15/extracted/lm_heads/lm_head_text.npy',
        'backbone': 'experiments/moss_m_exp2/weights_v15/MOSS_TTS_v15_backbone_q4km.gguf',
        'bridge': 'experiments/moss_m_exp2/bridge/libbackbone_bridge.so',
        'drama3_engine': 'src/drama3_optimized_engine.py', 'inference': 'src/inference.py',
        'dac_codec': 'src/dac_codec.py',
        'backup_engine': 'experiments/exp23_1b4/promotion/drama3_optimized_engine.comb17_backup.py'} .items():
        path = PROJECT / rel
        actual = sha256_file(path)
        expected = EXPECTED.get(name)
        if expected is None:
            expected = baseline_by_path[rel]['sha256']
        protected[name] = {'path': str(path), 'sha256': actual, 'expected_sha256': expected,
                           'unchanged': actual == expected}
    ok = all(x['unchanged'] for group in groups.values() for x in group.values()) and all(x['unchanged'] for x in protected.values())
    return {'groups': groups, 'protected_assets': protected, 'all_unchanged': ok}


def preflight() -> dict[str, Any]:
    if Path(sys.executable).resolve() != PYTHON.resolve():
        raise RuntimeError('wrong Python interpreter: ' + sys.executable)
    allowed = {'run_generation.py', 'generation_config.json', 'generation.log', '__pycache__', 'generated_audio_tokens'}
    if RUN.exists() and any(item.name not in allowed for item in RUN.iterdir()):
        raise FileExistsError('generation_run_005 contains unexpected data; refusing overwrite')
    token_dir = RUN/'generated_audio_tokens'
    if token_dir.exists() and any(token_dir.iterdir()):
        raise FileExistsError('generation_run_005/generated_audio_tokens is not empty; refusing overwrite')
    required = [GGUF, BRIDGE, TEXT_HEAD, EXTRACTED/'embeddings/embed_tokens.npy',
                EXP2/'weights_v15/extracted/qwen3_backbone/tokenizer.json',
                FIXTURES/'tunisian_ar_prompt_ids.npy', FIXTURES/'tunisian_ar_metadata.json',
                MOSS_MODEL/'config.json', TOKENIZER_V2/'config.json', TOKENIZER_V2/'model.safetensors.index.json']
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError('missing required assets: ' + ', '.join(missing))
    for name, path in [('backbone', GGUF), ('bridge', BRIDGE), ('text_head', TEXT_HEAD)]:
        got = sha256_file(path)
        if got != EXPECTED[name]:
            raise RuntimeError(f'{name} SHA256 mismatch: {got}')
    import numpy as np
    head = np.load(TEXT_HEAD, mmap_mode='r', allow_pickle=False)
    if head.shape != (155648, 4096) or head.dtype != np.float16:
        raise RuntimeError(f'invalid text head shape/dtype {head.shape}/{head.dtype}')
    emb = np.load(EXTRACTED/'embeddings/embed_tokens.npy', mmap_mode='r', allow_pickle=False)
    if emb.shape != (155648, 4096) or emb.dtype != np.float16:
        raise RuntimeError(f'invalid text embedding shape/dtype {emb.shape}/{emb.dtype}')
    for i in range(32):
        ah = np.load(HEAD_DIR/f'lm_head_audio_{i:02d}.npy', mmap_mode='r', allow_pickle=False)
        ae = np.load(EMBED_DIR/f'emb_ext_{i:02d}.npy', mmap_mode='r', allow_pickle=False)
        if ah.shape != (1025, 4096) or ah.dtype != np.float16 or ae.shape != (1025, 4096) or ae.dtype != np.float16:
            raise RuntimeError(f'invalid audio head/embedding {i}: {ah.shape}/{ah.dtype}, {ae.shape}/{ae.dtype}')
    fixture_ids = np.load(FIXTURES/'tunisian_ar_prompt_ids.npy', mmap_mode='r', allow_pickle=False)
    fixture_meta = json.loads((FIXTURES/'tunisian_ar_metadata.json').read_text())
    if fixture_ids.shape != (102, 33) or fixture_ids.dtype != np.int64:
        raise RuntimeError(f'invalid Tunisian fixture shape/dtype {fixture_ids.shape}/{fixture_ids.dtype}')
    if hashlib.sha256(fixture_ids.tobytes(order='C')).hexdigest() != fixture_meta['prompt_ids_sha256']:
        raise RuntimeError('Tunisian fixture prompt ID hash mismatch')
    if fixture_meta.get('text') != TEXT or fixture_meta.get('language') != LANGUAGE:
        raise RuntimeError('Tunisian fixture text/language mismatch')
    tokenizer_config = json.loads((MOSS_MODEL/'config.json').read_text())
    if tokenizer_config.get('model_type') != 'moss_tts_delay' or tokenizer_config.get('n_vq') != 32:
        raise RuntimeError('unexpected MOSS-TTS v1.5 model configuration')
    tcfg = json.loads((TOKENIZER_V2/'config.json').read_text())
    if (tcfg.get('sampling_rate'), tcfg.get('number_channels'), tcfg.get('quantizer_kwargs', {}).get('num_quantizers')) != (48000, 2, 32):
        raise RuntimeError('unexpected MOSS Audio Tokenizer v2 config')
    index = json.loads((TOKENIZER_V2/'model.safetensors.index.json').read_text())
    shards = sorted(set(index['weight_map'].values()))
    shard_info = []
    for shard in shards:
        p = TOKENIZER_V2/shard
        if not p.is_file():
            raise FileNotFoundError('missing tokenizer shard: ' + str(p))
        shard_info.append({'path': str(p), 'size_bytes': p.stat().st_size})
    if shutil.disk_usage(PROJECT).free < 10 * 1024**3:
        raise RuntimeError('less than 10 GiB disk space available for run outputs')
    snap = {'meminfo': meminfo(), 'psi': psi(), 'gpu': gpu()}
    if snap['meminfo'].get('MemAvailable_MiB', 0) < MIN_START_MIB:
        raise MemoryError('initial MemAvailable below 5 GiB')
    if snap['psi']['full']['avg10'] >= PSI_LIMIT:
        raise MemoryError('initial PSI full avg10 already >=8%')
    if snap['gpu']['free_MiB'] < 2600:
        raise MemoryError('initial GPU free memory below inherited 2600 MiB guard')
    processes = subprocess.check_output(['ps', '-eo', 'pid=,comm=,args='], text=True).splitlines()
    active = []
    for line in processes:
        parts = line.strip().split(None, 2)
        if len(parts) < 3 or int(parts[0]) == os.getpid():
            continue
        comm, args = parts[1], parts[2]
        if comm.startswith('python') and ('moss' in args.lower() or 'run_generation.py' in args.lower()):
            active.append(line.strip())
    if active:
        raise RuntimeError('conflicting MOSS process detected: ' + repr(active))
    integrity = check_integrity()
    if not integrity['all_unchanged']:
        raise RuntimeError('preflight protected/evidence integrity check failed')
    assets_to_hash = [FIXTURES/'tunisian_ar_prompt_ids.npy', FIXTURES/'tunisian_ar_metadata.json',
                      EXTRACTED/'embeddings/embed_tokens.npy',
                      EXP2/'weights_v15/extracted/qwen3_backbone/tokenizer.json',
                      MOSS_MODEL/'config.json', TOKENIZER_V2/'config.json',
                      TOKENIZER_V2/'model.safetensors.index.json']
    assets_to_hash += [HEAD_DIR/f'lm_head_audio_{i:02d}.npy' for i in range(32)]
    assets_to_hash += [EMBED_DIR/f'emb_ext_{i:02d}.npy' for i in range(32)]
    assets_to_hash += [TOKENIZER_V2/name for name in shards]
    asset_hashes = {str(p.relative_to(PROJECT)): {'sha256': sha256_file(p), 'size_bytes': p.stat().st_size}
                    for p in assets_to_hash}
    return {'timestamp': stamp(), 'interpreter': sys.executable, 'python_version': sys.version,
            'platform': platform.platform(), 'project_revision': 'e67c3af90c539c7cd018ea9d11563b93126a5423',
            'tokenizer_revision': 'f6e20e543b33d2c252a7ef71bdf8aa71e5ff9166',
            'verified_hashes': {k: sha256_file(v) for k, v in [('backbone', GGUF), ('bridge', BRIDGE), ('text_head_fp16', TEXT_HEAD)]},
            'prompt': {'text': TEXT, 'language': LANGUAGE, 'construction': 'official build_generation_prompt'},
            'audio_heads_count': 32, 'audio_embeddings_count': 32, 'audio_tokenizer_shards': shard_info,
            'asset_hashes': asset_hashes,
            'audio_tokenizer_config': {'sample_rate_hz': tcfg['sampling_rate'], 'channels': tcfg['number_channels'],
                                       'quantizers': tcfg['quantizer_kwargs']['num_quantizers']},
            'disk_free_bytes': shutil.disk_usage(PROJECT).free, 'system': snap, 'integrity': integrity}


def configure_bridge():
    lib = ctypes.CDLL(str(BRIDGE))
    lib.bridge_create.argtypes = [ctypes.c_char_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
                                  ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
    lib.bridge_create.restype = ctypes.c_void_p
    for name in ('bridge_n_embd', 'bridge_n_vocab'):
        fn = getattr(lib, name)
        fn.argtypes = [ctypes.c_void_p]
        fn.restype = ctypes.c_int32
    lib.bridge_free.argtypes = [ctypes.c_void_p]
    lib.bridge_free.restype = None
    return lib


def write_generation_report(metrics: dict[str, Any], config: dict[str, Any], integrity: dict[str, Any]) -> None:
    lines = [f'# MOSS-TTS v1.5 guarded Tunisian generation — {metrics["classification"]}', '',
             f'- Real autoregressive generation started: **{metrics.get("generation_started", False)}**',
             f'- Audio token rows completed: **{metrics.get("completed_steps", 0)}**',
             f'- All 32 audio heads used: **{metrics.get("all_32_audio_heads_used", False)}**',
             f'- FP32 text projection used on every step: **{metrics.get("fp32_text_projection_every_step", False)}**',
             f'- Tokenizer v2 decode completed: **{metrics.get("tokenizer_decode_success", False)}**',
             f'- WAV: `{metrics.get("wav_path", "not produced")}`',
             f'- Sample rate / channels: `{metrics.get("sample_rate_hz")}` / `{metrics.get("channels")}`',
             f'- Duration: `{metrics.get("duration_seconds")}` s',
             f'- RMS / peak / clipped fraction: `{metrics.get("rms")}` / `{metrics.get("peak")}` / `{metrics.get("clipped_fraction")}`',
             f'- Peak GPU used (device-wide): `{metrics.get("peak_gpu_used_MiB")}` MiB',
             f'- Peak RSS / PSS: `{metrics.get("peak_rss_MiB")}` / `{metrics.get("peak_pss_MiB")}` MiB',
             f'- Minimum MemAvailable: `{metrics.get("minimum_MemAvailable_MiB")}` MiB',
             f'- Maximum PSI full avg10: `{metrics.get("maximum_PSI_full_avg10_percent")}`%',
             f'- Maximum swap used: `{metrics.get("maximum_swap_used_MiB")}` MiB',
             f'- Maximum rolling 10-second swap-in + swap-out: `{metrics.get("maximum_swap_rolling_10s_MiB")}` MiB',
             f'- Guard triggered: `{metrics.get("guard_triggered")}`; thresholds: MemAvailable < {MIN_ABORT_MIB} MiB, PSI full avg10 >= {PSI_LIMIT}% for {PSI_SUSTAIN_S}s, rolling 10s swap >= {SWAP_LIMIT_MIB_10S} MiB.',
             f'- Protected hashes unchanged: `{integrity.get("all_unchanged")}`', '',
             '## Milestones', '',
             f'- Backbone loaded: `{metrics.get("backbone_loaded", False)}`',
             f'- FP32 text head loaded: `{metrics.get("fp32_text_head_loaded", False)}`',
             f'- Audio heads loaded: `{metrics.get("audio_heads_loaded_count", 0)}/32`',
             f'- Embeddings loaded: `{metrics.get("embeddings_loaded", False)}`',
             f'- Prefill completed: `{metrics.get("prefill_completed", False)}`',
             f'- First audio token generated: `{metrics.get("first_audio_token_generated", False)}`',
             f'- Autoregressive generation completed: `{metrics.get("generation_completed", False)}`',
             f'- Tokenizer v2 loaded: `{metrics.get("tokenizer_v2_loaded", False)}`',
             f'- WAV decoded: `{metrics.get("wav_decoded", False)}`',
             f'- WAV validated: `{metrics.get("wav_validated", False)}`', '',
             '## Execution details', '',
             f'- Prompt fixture: `{FIXTURE_ID}`; prompt: `{TEXT}`',
             f'- Seed: `{SEED}`; seeded official MOSS-TTS sampling defaults (text temperature 1.5, audio temperature 1.7).',
             f'- Backbone: Q4_K_M, ngl=16; text LM head materialized as independent C-contiguous FP32.',
             f'- Sampling steps: `{metrics.get("completed_steps")}/{MAX_NEW_TOKENS}`; stop reason: `{metrics.get("stop_reason")}`.',
             f'- Backbone load / prefill / generation seconds: `{metrics.get("backbone_load_seconds")}` / `{metrics.get("prefill_seconds")}` / `{metrics.get("generation_seconds")}`.',
             f'- Tokenizer load / decode seconds: `{metrics.get("tokenizer_load_seconds")}` / `{metrics.get("tokenizer_decode_seconds")}`.',
             f'- Minimum recovery MemAvailable: `{metrics.get("recovery_minimum_MemAvailable_MiB")}` MiB.', '',
             '## Integrity and interpretation', '',
             f'- Protected evidence and production asset integrity: `{integrity.get("all_unchanged")}`.',
             f'- Generated token rows are saved in `generated_audio_tokens/token_rows.jsonl` and `generated_audio_tokens/token_rows.npy`.',
             '- The waveform is decoded from the generated 32-codebook tokens using the local MOSS-Audio-Tokenizer-v2 weights.',
             '- GPU memory figures are device-wide and may include unrelated processes.',
             f'- Run directory: `{RUN}`.', '']
    (RUN/'generation_report.md').write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    global STATUS, SAMPLER, CURRENT_STEP
    import numpy as np
    if Path(sys.executable).resolve() != PYTHON.resolve():
        raise RuntimeError('wrong Python interpreter: ' + sys.executable)
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN/'generated_audio_tokens').mkdir(parents=True, exist_ok=True)
    log_path = RUN/'generation.log'
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s',
                        handlers=[logging.FileHandler(log_path, encoding='utf-8'), logging.StreamHandler(sys.stdout)])
    config = {'run_id': RUN.name, 'created_at': stamp(), 'model': 'OpenMOSS-Team/MOSS-TTS-v1.5',
              'model_revision': 'e67c3af90c539c7cd018ea9d11563b93126a5423',
              'audio_tokenizer': 'OpenMOSS-Team/MOSS-Audio-Tokenizer-v2',
              'audio_tokenizer_revision': 'f6e20e543b33d2c252a7ef71bdf8aa71e5ff9166',
              'prompt_fixture': FIXTURE_ID, 'prompt_text': TEXT, 'language': LANGUAGE, 'prompt_builder': 'official build_generation_prompt', 'seed': SEED,
              'sampling': {'text_temperature': 1.5, 'text_top_p': 1.0, 'text_top_k': 50,
                           'audio_temperature': 1.7, 'audio_top_p': 0.8, 'audio_top_k': 25,
                           'audio_repetition_penalty': 1.0, 'mode': 'official_model_defaults'},
              'generation': {'max_new_tokens': MAX_NEW_TOKENS, 'ngl': 16, 'n_ctx': 2048,
                             'n_batch': 64, 'n_threads': 4, 'all_audio_heads': 32,
                             'text_head_dtype': 'float32', 'text_head_layout': 'C-contiguous [vocab, hidden]'},
              'guards': {'initial_MemAvailable_min_MiB': MIN_START_MIB, 'abort_MemAvailable_below_MiB': MIN_ABORT_MIB,
                         'PSI_full_avg10_percent': PSI_LIMIT, 'PSI_sustained_seconds': PSI_SUSTAIN_S,
                         'rolling_10s_swap_in_plus_out_MiB': SWAP_LIMIT_MIB_10S,
                         'sampler_interval_seconds': SAMPLE_S}}
    atomic_json(RUN/'generation_config.json', config)
    metrics: dict[str, Any] = {'classification': 'PREFLIGHT_FAILED', 'generation_started': False,
                               'completed_steps': 0, 'all_32_audio_heads_used': False,
                               'fp32_text_projection_every_step': False, 'tokenizer_decode_success': False,
                               'guard_triggered': False, 'backbone_loaded': False,
                               'fp32_text_head_loaded': False, 'audio_heads_loaded_count': 0,
                               'embeddings_loaded': False, 'prefill_completed': False,
                               'first_audio_token_generated': False, 'generation_completed': False,
                               'tokenizer_v2_loaded': False, 'wav_decoded': False, 'wav_validated': False,
                               'audio_token_ids_count': 0, 'audio_head_usage': [False]*32}
    preflight_record = None
    integrity_after = None
    backbone = embedder = fp32_head = audio_stacked = None
    prompt = audio_codes = None
    bridge = handle = None
    try:
        LOG.info('Starting read-only preflight')
        preflight_record = preflight()
        atomic_json(RUN/'preflight.json', preflight_record)
        atomic_json(RUN/'integrity_report.json', preflight_record['integrity'])
        LOG.info('Preflight passed; MemAvailable %.1f MiB; GPU free %s MiB',
                 preflight_record['system']['meminfo']['MemAvailable_MiB'], preflight_record['system']['gpu']['free_MiB'])
        np.random.seed(SEED)
        sys.path.insert(0, str(EXP2/'MOSS-TTS'))
        import moss_tts_delay.llama_cpp.backbone as backbone_module
        backbone_module._find_bridge_lib = lambda: BRIDGE
        LlamaCppBackbone = backbone_module.LlamaCppBackbone
        from moss_tts_delay.llama_cpp.embedding import EmbeddingLookup
        from moss_tts_delay.llama_cpp.delay_state import SamplingConfig, init_delay_state, step as delay_step, extract_audio_segments
        from moss_tts_delay.llama_cpp.processor import Tokenizer

        SAMPLER = GuardSampler()
        SAMPLER.start()
        SAMPLER.check()
        LOG.info('Loading Q4_K_M backbone at ngl=16')
        t0 = time.perf_counter()
        backbone = LlamaCppBackbone(GGUF, n_ctx=2048, n_batch=64, n_threads=4, n_gpu_layers=16,
                                    type_k='f16', type_v='f16', flash_attn=True)
        metrics['backbone_load_seconds'] = time.perf_counter()-t0
        bridge = backbone._lib
        handle = backbone._handle
        if backbone.n_embd != 4096 or backbone.n_vocab != 155648:
            raise RuntimeError(f'unexpected backbone dims {backbone.n_embd}/{backbone.n_vocab}')
        metrics['backbone_loaded'] = True
        SAMPLER.check()
        LOG.info('Materializing independent FP32 text LM head')
        source = np.load(TEXT_HEAD, mmap_mode='r', allow_pickle=False)
        t0 = time.perf_counter()
        fp32_head = np.array(source, dtype=np.float32, order='C', copy=True)
        metrics['fp32_head_materialize_seconds'] = time.perf_counter()-t0
        del source
        if fp32_head.shape != (155648, 4096) or fp32_head.dtype != np.float32 or not fp32_head.flags.c_contiguous:
            raise RuntimeError('FP32 text head failed shape/dtype/contiguity validation')
        metrics['fp32_text_head_loaded'] = True
        SAMPLER.check()
        LOG.info('Loading 32 FP32 audio prediction heads and FP32 embedding tables')
        audio_stacked = np.empty((32*1025, 4096), dtype=np.float32)
        for i in range(32):
            a = np.load(HEAD_DIR/f'lm_head_audio_{i:02d}.npy', mmap_mode='r', allow_pickle=False)
            audio_stacked[i*1025:(i+1)*1025] = a
            del a
            metrics['audio_heads_loaded_count'] = i + 1
            if i % 8 == 7:
                SAMPLER.check()
        embedder = EmbeddingLookup(EMBED_DIR, dtype=np.float32)
        metrics['embeddings_loaded'] = True
        SAMPLER.check()
        tokenizer = Tokenizer(EXTRACTED/'qwen3_backbone')
        from moss_tts_delay.llama_cpp.processor import build_generation_prompt
        prompt = build_generation_prompt(tokenizer, text=TEXT, language=LANGUAGE)
        if prompt.ndim != 2 or prompt.shape[1] != 33 or prompt.dtype != np.int64:
            raise RuntimeError(f'official prompt builder returned unexpected shape/dtype {prompt.shape}/{prompt.dtype}')
        fixture_prompt = np.load(FIXTURES/'tunisian_ar_prompt_ids.npy', allow_pickle=False)
        if not np.array_equal(prompt, fixture_prompt):
            raise RuntimeError('official prompt builder output differs from the saved Tunisian fixture')
        metrics['prompt_fixture_match'] = True
        SAMPLER.check()
        if int(prompt[:, 0].max()) >= backbone.n_vocab or tokenizer.id_to_token(151652) != '<|audio_start|>':
            raise RuntimeError('official tokenizer prompt IDs or audio-start token do not match the backbone vocabulary')
        metrics['tokenizer_vocab_size'] = tokenizer.vocab_size
        if prompt.shape[0] + MAX_NEW_TOKENS > backbone.n_ctx:
            raise RuntimeError(f'prompt plus generation limit exceeds context: {prompt.shape[0]}+{MAX_NEW_TOKENS}>{backbone.n_ctx}')
        RUN.joinpath('generated_audio_tokens').mkdir(parents=True, exist_ok=True)
        fd, prompt_tmp = tempfile.mkstemp(prefix='.prompt_input_ids.', suffix='.npy.tmp', dir=RUN)
        os.close(fd)
        try:
            with open(prompt_tmp, 'wb') as f:
                np.save(f, prompt, allow_pickle=False); f.flush(); os.fsync(f.fileno())
            os.replace(prompt_tmp, RUN/'prompt_input_ids.npy'); fsync_dir(RUN)
        finally:
            Path(prompt_tmp).unlink(missing_ok=True)
        state = init_delay_state(prompt)
        sampling = SamplingConfig(text_temperature=1.5, text_top_p=1.0, text_top_k=50,
                                  audio_temperature=1.7, audio_top_p=0.8, audio_top_k=25,
                                  audio_repetition_penalty=1.0)
        LOG.info('Prompt verified: %d rows × 33 channels; prefill begins', prompt.shape[0])
        backbone.clear_kv()
        t0 = time.perf_counter()
        prompt_embeds = embedder(prompt[np.newaxis, :, :])[0]
        backbone.decode_batch(prompt_embeds, pos_start=0, output_last=True)
        metrics['prefill_seconds'] = time.perf_counter()-t0
        metrics['prefill_completed'] = True
        del prompt_embeds
        SAMPLER.check()
        metrics['generation_started'] = True
        STATUS = 'GENERATION_ABORTED'
        metrics['classification'] = STATUS
        metrics['generation_started_at'] = stamp()
        metrics['generation_steps'] = []
        rows: list[np.ndarray] = []
        pos = int(prompt.shape[0])
        generation_t0 = time.perf_counter()
        for step_idx in range(MAX_NEW_TOKENS):
            SAMPLER.check()
            CURRENT_STEP = {'step': step_idx, 'stage': 'text_and_audio_projection'}
            t_step = time.perf_counter()
            hidden = backbone.get_hidden_state(-1)
            # The actual text decision uses the independently materialized FP32 head every step.
            t_text = time.perf_counter()
            text_logits = fp32_head @ hidden
            text_ms = (time.perf_counter()-t_text)*1000
            if not np.isfinite(text_logits).all():
                raise FloatingPointError(f'non-finite FP32 text logits at step {step_idx}')
            t_audio = time.perf_counter()
            audio_logits = (audio_stacked @ hidden).reshape(32, 1025)
            audio_ms = (time.perf_counter()-t_audio)*1000
            SAMPLER.check()
            CURRENT_STEP['stage'] = 'delay_sampling'
            t_sample = time.perf_counter()
            next_ids = delay_step(state, text_logits, audio_logits, sampling)
            sample_ms = (time.perf_counter()-t_sample)*1000
            if next_ids.shape != (33,) or next_ids.dtype != np.int64:
                raise RuntimeError(f'invalid generated row {next_ids.shape}/{next_ids.dtype}')
            CURRENT_STEP['stage'] = 'backbone_decode'
            embd = embedder(next_ids[np.newaxis, :])[0]
            backbone.decode_single(embd, pos=pos, output=True)
            pos += 1
            row = next_ids.copy()
            rows.append(row)
            valid_audio_ids = row[1:] < 1024
            metrics['audio_token_ids_count'] += int(np.count_nonzero(valid_audio_ids))
            metrics['first_audio_token_generated'] = bool(metrics['first_audio_token_generated'] or np.any(valid_audio_ids))
            metrics['audio_head_usage'] = [bool(old or used) for old, used in zip(metrics['audio_head_usage'], valid_audio_ids)]
            token_record = {'step': step_idx, 'timestamp': stamp(), 'text_token_id': int(row[0]),
                            'audio_token_ids': [int(x) for x in row[1:]],
                            'text_token': tokenizer.id_to_token(int(row[0])),
                            'timing_ms': {'text_fp32_projection': text_ms, 'all_32_audio_heads_projection': audio_ms,
                                          'delay_sampling': sample_ms, 'backbone_decode': (time.perf_counter()-t_step)*1000},
                            'model_state': {'audio_length': state.audio_length, 'delayed_length': int(state.delayed_length),
                                            'is_audio': state.is_audio, 'is_stopping': state.is_stopping,
                                            'time_step': state.time_step}, 'completed': True}
            append_jsonl(RUN/'generated_audio_tokens/token_rows.jsonl', token_record)
            metrics['completed_steps'] = len(rows)
            SAMPLER.completed_steps = len(rows)
            metrics['generation_steps'].append(token_record['timing_ms'])
            CURRENT_STEP = {'step': step_idx, 'stage': 'completed'}
            if step_idx % 10 == 0:
                LOG.info('Autoregressive step %d complete; text=%d; audio rows=%d', step_idx+1, int(row[0]), len(rows))
            if state.is_stopping:
                metrics['stop_reason'] = 'official_im_end_token'
                break
        metrics['generation_seconds'] = time.perf_counter()-generation_t0
        metrics['generation_completed_at'] = stamp()
        metrics['generation_completed'] = bool(state.is_stopping)
        metrics['fp32_text_projection_every_step'] = bool(rows) and len(metrics['generation_steps']) == len(rows)
        metrics['all_32_audio_heads_used'] = bool(rows) and all(metrics['audio_head_usage'])
        token_matrix = np.stack(rows, axis=0) if rows else np.zeros((0,33), dtype=np.int64)
        fd, tmp = tempfile.mkstemp(prefix='.token_rows.', suffix='.npy.tmp', dir=RUN/'generated_audio_tokens')
        os.close(fd)
        try:
            with open(tmp, 'wb') as f:
                np.save(f, token_matrix, allow_pickle=False)
                f.flush(); os.fsync(f.fileno())
            os.replace(tmp, RUN/'generated_audio_tokens/token_rows.npy')
            fsync_dir(RUN/'generated_audio_tokens')
        finally:
            Path(tmp).unlink(missing_ok=True)
        if not rows:
            raise RuntimeError('autoregressive loop produced no rows')
        generated_text = tokenizer.decode([int(x) for x in token_matrix[:,0]])
        atomic_json(RUN/'generated_audio_tokens/generated_text.json', {'text': generated_text})
        metrics['generation_ended_with_im_end'] = bool(state.is_stopping)
        if not state.is_stopping:
            raise RuntimeError(f'generation reached max_new_tokens={MAX_NEW_TOKENS} without official im_end stop token')
        audio_segments = extract_audio_segments(token_matrix[:,1:])
        if not audio_segments:
            raise RuntimeError('no complete non-padding audio segment after official de-delay parsing')
        audio_codes = np.concatenate(audio_segments, axis=0)
        if audio_codes.shape[1] != 32 or not np.all((audio_codes >= 0) & (audio_codes < 1024)):
            raise RuntimeError(f'invalid de-delayed audio code matrix {audio_codes.shape}')
        fd, tmp = tempfile.mkstemp(prefix='.audio_codes.', suffix='.npy.tmp', dir=RUN/'generated_audio_tokens')
        os.close(fd)
        try:
            with open(tmp, 'wb') as f:
                np.save(f, audio_codes, allow_pickle=False); f.flush(); os.fsync(f.fileno())
            os.replace(tmp, RUN/'generated_audio_tokens/audio_codes.npy')
            fsync_dir(RUN/'generated_audio_tokens')
        finally:
            Path(tmp).unlink(missing_ok=True)
        metrics['audio_token_frames'] = int(audio_codes.shape[0])
        metrics['generated_text'] = generated_text
        LOG.info('Generated %d autoregressive rows and %d complete 32-codebook audio frames', len(rows), len(audio_codes))
        STATUS = 'GENERATION_ABORTED'  # Until tokenizer v2 decoding and WAV validation both pass.

        # Required ordered release: FP32 text head first, then backbone context.
        fp32_head = None
        gc.collect()
        metrics['fp32_head_released_at'] = stamp()
        audio_stacked = None
        embedder = None
        gc.collect()
        backbone.close()
        backbone = None
        handle = None
        gc.collect()
        metrics['backbone_released_at'] = stamp()
        metrics['gpu_after_backbone_release'] = gpu()
        LOG.info('Generation memory released; observing recovery for %.1f seconds', RECOVERY_S)
        recovery = []
        recovery_start = time.monotonic()
        due = recovery_start
        while time.monotonic()-recovery_start < RECOVERY_S:
            SAMPLER.check()
            if time.monotonic() < due:
                time.sleep(due-time.monotonic())
            recovery.append(snapshot('post_backbone_recovery'))
            due = max(due+SAMPLE_S, time.monotonic()+0.001)
        atomic_json(RUN/'recovery_monitor.json', recovery)
        metrics['recovery_minimum_MemAvailable_MiB'] = min(x['meminfo']['MemAvailable_MiB'] for x in recovery)

        LOG.info('Loading local MOSS Audio Tokenizer v2 on CPU')
        SAMPLER.check()
        import torch
        from transformers import AutoModel
        torch.set_num_threads(4)
        torch.manual_seed(SEED)
        t0 = time.perf_counter()
        audio_model = AutoModel.from_pretrained(str(TOKENIZER_V2), trust_remote_code=True,
                                                local_files_only=True, low_cpu_mem_usage=True,
                                                torch_dtype=torch.float32)
        audio_model.eval()
        if hasattr(audio_model, 'set_attention_implementation'):
            audio_model.set_attention_implementation('sdpa')
        audio_model.to('cpu')
        metrics['tokenizer_load_seconds'] = time.perf_counter()-t0
        metrics['tokenizer_config'] = {'sampling_rate_hz': int(audio_model.sampling_rate),
                                       'channels': int(audio_model.number_channels),
                                       'quantizers': 32, 'device': str(next(audio_model.parameters()).device)}
        metrics['tokenizer_v2_loaded'] = True
        SAMPLER.check()
        t0 = time.perf_counter()
        codes_tensor = torch.from_numpy(audio_codes.T.copy()).to(dtype=torch.long).unsqueeze(1)
        with torch.inference_mode():
            decoded = audio_model.decode(codes_tensor, return_dict=True, chunk_duration=8)
        metrics['tokenizer_decode_seconds'] = time.perf_counter()-t0
        if decoded.audio is None or decoded.audio_lengths is None:
            raise RuntimeError('tokenizer v2 returned no audio or lengths')
        valid_len = int(decoded.audio_lengths[0].item())
        waveform = decoded.audio[0, :, :valid_len].detach().to(dtype=torch.float32, device='cpu').numpy().T.copy()
        if waveform.ndim != 2 or waveform.shape[1] != int(audio_model.number_channels):
            raise RuntimeError(f'unexpected decoded waveform shape {waveform.shape}')
        sr = int(audio_model.sampling_rate)
        if sr != int(json.loads((TOKENIZER_V2/'config.json').read_text())['sampling_rate']):
            raise RuntimeError('decoder sample rate differs from tokenizer config')
        if waveform.shape[0] <= 0 or not np.isfinite(waveform).all():
            raise RuntimeError('decoded waveform is empty or contains non-finite samples')
        rms = float(np.sqrt(np.mean(np.square(waveform, dtype=np.float64))))
        peak = float(np.max(np.abs(waveform)))
        clipped = float(np.mean(np.abs(waveform) >= 0.999))
        if rms <= 0 or peak <= 0:
            raise RuntimeError('decoded waveform is silent')
        metrics['wav_decoded'] = True
        import soundfile as sf
        wav_path = RUN/'hello_world.wav'
        fd, tmp = tempfile.mkstemp(prefix='.generated_audio.', suffix='.wav.tmp', dir=RUN)
        os.close(fd)
        try:
            sf.write(tmp, waveform, sr, format='WAV', subtype='PCM_24')
            with open(tmp, 'rb') as f:
                os.fsync(f.fileno())
            os.replace(tmp, wav_path)
            fsync_dir(RUN)
        finally:
            Path(tmp).unlink(missing_ok=True)
        info = sf.info(str(wav_path))
        if info.samplerate != sr or info.channels != waveform.shape[1] or info.frames <= 0:
            raise RuntimeError('written WAV metadata validation failed')
        reread, reread_sr = sf.read(str(wav_path), dtype='float32', always_2d=True)
        if reread_sr != sr or not np.isfinite(reread).all() or float(np.sqrt(np.mean(reread.astype(np.float64)**2))) <= 0:
            raise RuntimeError('WAV read-back validation failed')
        metrics['wav_validated'] = True
        metrics.update({'tokenizer_decode_success': True, 'wav_path': str(wav_path), 'sample_rate_hz': sr,
                        'channels': int(waveform.shape[1]), 'samples': int(waveform.shape[0]),
                        'duration_seconds': float(waveform.shape[0]/sr), 'rms': rms, 'peak': peak,
                        'clipped_fraction': clipped, 'wav_bytes': wav_path.stat().st_size,
                        'wav_sha256': sha256_file(wav_path)})
        atomic_json(RUN/'audio_validation.json', {
            'valid': True, 'path': str(wav_path), 'sample_rate_hz': sr,
            'channels': int(waveform.shape[1]), 'samples': int(waveform.shape[0]),
            'duration_seconds': float(waveform.shape[0]/sr), 'rms': rms, 'peak': peak,
            'clipped_fraction': clipped, 'finite_samples': True, 'non_silent': True,
            'wav_bytes': wav_path.stat().st_size, 'wav_sha256': metrics['wav_sha256'],
            'soundfile_readback': {'sample_rate_hz': int(reread_sr), 'shape': list(reread.shape),
                                   'finite': bool(np.isfinite(reread).all())}})
        STATUS = 'AUDIO_GENERATION_SUCCESS'
        metrics['classification'] = STATUS
        metrics['tokenizer_decode_success'] = True
        LOG.info('WAV validated: %s (%d Hz, %d channels, %.3f s)', wav_path, sr, waveform.shape[1], waveform.shape[0]/sr)
        del audio_model, decoded, codes_tensor, waveform, reread
        gc.collect()
    except BaseException as exc:
        if SAMPLER is not None and SAMPLER.trigger.is_set():
            STATUS = 'GENERATION_ABORTED'
            metrics['guard_triggered'] = True
        elif metrics.get('generation_started') and metrics.get('audio_token_frames'):
            STATUS = 'TOKENIZER_DECODE_FAILED'
            metrics['tokenizer_error'] = ''.join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        else:
            STATUS = 'GENERATION_ABORTED'
        metrics['classification'] = STATUS
        metrics['error'] = ''.join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        LOG.error('Run stopped as %s: %s', STATUS, exc)
        atomic_json(RUN/'error.json', {'classification': STATUS, 'error': metrics['error'], 'timestamp': stamp(),
                                       'last_completed_step': metrics.get('completed_steps', 0)-1,
                                       'currently_executing': CURRENT_STEP,
                                       'completed_token_rows': metrics.get('completed_steps', 0),
                                       'audio_token_ids_count': metrics.get('audio_token_ids_count', 0),
                                       'system': snapshot('fatal_error') if SAMPLER is not None else None})
    finally:
        # Ensure FP32 memory is released before the backbone on every failure path.
        fp32_head = None
        audio_stacked = None
        embedder = None
        gc.collect()
        if backbone is not None:
            try:
                backbone.close()
            except Exception:
                LOG.exception('backbone close failed')
            backbone = None
        gc.collect()
        if SAMPLER is not None and SAMPLER.trigger.is_set():
            recovery = []
            recovery_start = time.monotonic()
            due = recovery_start
            while time.monotonic() - recovery_start < RECOVERY_S:
                if time.monotonic() < due:
                    time.sleep(due - time.monotonic())
                recovery.append(snapshot('post_abort_recovery'))
                due = max(due + SAMPLE_S, time.monotonic() + 0.001)
            atomic_json(RUN/'recovery_monitor.json', recovery)
            metrics['recovery_minimum_MemAvailable_MiB'] = min(x['meminfo']['MemAvailable_MiB'] for x in recovery)
            metrics['recovery_end_MemAvailable_MiB'] = recovery[-1]['meminfo']['MemAvailable_MiB']
        if SAMPLER is not None:
            SAMPLER.stop()
            if SAMPLER.trigger.is_set():
                STATUS = 'GENERATION_ABORTED'
                metrics['guard_triggered'] = True
            metrics['guard_reasons'] = SAMPLER.reasons
            metrics['sampler_errors'] = SAMPLER.errors
        try:
            integrity_after = check_integrity()
        except Exception as integrity_exc:
            integrity_after = {'all_unchanged': False, 'error': repr(integrity_exc)}
        metrics['classification'] = STATUS
        metrics['guard_triggered'] = bool(SAMPLER and SAMPLER.trigger.is_set())
        if SAMPLER and SAMPLER.latest:
            rows = []
            monitor_path = RUN/'memory_psi_monitor.jsonl'
            if monitor_path.exists():
                rows = [json.loads(x) for x in monitor_path.read_text().splitlines() if x.strip()]
            metrics['monitor_samples'] = len(rows)
            metrics['peak_gpu_used_MiB'] = max((x['gpu']['used_MiB'] for x in rows), default=None)
            metrics['peak_rss_MiB'] = max((x['process']['smaps_rollup_MiB'].get('Rss', 0) for x in rows), default=None)
            metrics['peak_pss_MiB'] = max((x['process']['smaps_rollup_MiB'].get('Pss', 0) for x in rows), default=None)
            metrics['minimum_MemAvailable_MiB'] = min((x['meminfo']['MemAvailable_MiB'] for x in rows), default=None)
            metrics['maximum_PSI_full_avg10_percent'] = max((x['psi']['full']['avg10'] for x in rows), default=None)
            metrics['maximum_swap_used_MiB'] = max((x['meminfo'].get('SwapTotal_MiB', 0)-x['meminfo'].get('SwapFree_MiB', 0) for x in rows), default=None)
            metrics['maximum_swap_in_sample_MiB'] = max((x['swap_delta_since_previous_sample_MiB']['in'] for x in rows), default=None)
            metrics['maximum_swap_out_sample_MiB'] = max((x['swap_delta_since_previous_sample_MiB']['out'] for x in rows), default=None)
            metrics['maximum_swap_rolling_10s_MiB'] = max((x['swap_rolling_10s_MiB']['in']+x['swap_rolling_10s_MiB']['out'] for x in rows), default=None)
            metrics['sampler_errors'] = SAMPLER.errors
        if preflight_record is not None:
            asset_integrity = {}
            for rel, expected in preflight_record['asset_hashes'].items():
                actual = sha256_file(PROJECT/rel)
                asset_integrity[rel] = {'sha256_before': expected['sha256'], 'sha256_after': actual,
                                        'unchanged': actual == expected['sha256']}
            integrity_after['runtime_assets'] = asset_integrity
            integrity_after['all_unchanged'] = bool(integrity_after.get('all_unchanged')) and all(
                x['unchanged'] for x in asset_integrity.values())
        if not (RUN/'preflight.json').exists():
            atomic_json(RUN/'preflight.json', {'status': 'PREFLIGHT_FAILED', 'timestamp': stamp(),
                                               'error': metrics.get('error')})
        # Ensure the complete generated prefix remains available even if natural termination was not reached.
        token_jsonl = RUN/'generated_audio_tokens/token_rows.jsonl'
        token_npy = RUN/'generated_audio_tokens/token_rows.npy'
        if token_jsonl.is_file() and not token_npy.is_file():
            import numpy as np
            records = [json.loads(line) for line in token_jsonl.read_text(encoding='utf-8').splitlines() if line.strip()]
            matrix = np.asarray([[int(row['text_token_id']), *[int(x) for x in row['audio_token_ids']]]
                                 for row in records], dtype=np.int64)
            if matrix.ndim == 2 and matrix.shape[1] == 33:
                fd, tmp = tempfile.mkstemp(prefix='.token_rows.', suffix='.npy.tmp', dir=RUN/'generated_audio_tokens')
                try:
                    with os.fdopen(fd, 'wb') as f:
                        np.save(f, matrix, allow_pickle=False); f.flush(); os.fsync(f.fileno())
                    os.replace(tmp, token_npy); fsync_dir(RUN/'generated_audio_tokens')
                finally:
                    Path(tmp).unlink(missing_ok=True)
        short_report = [
            '# MOSS-TTS v1.5 — Tunisian Arabic generation diagnostics', '',
            f'- Text: `{TEXT}`',
            f'- Generation completed naturally: **{bool(metrics.get('generation_completed'))}**',
            f'- Stop reason: `{metrics.get('stop_reason') or 'not reached'}`',
            f'- Completed generation rows: **{metrics.get('completed_steps', 0)}**',
            f'- Generated audio token IDs: **{metrics.get('audio_token_ids_count', 0)}**',
            f'- Complete audio frames (if decoded): **{metrics.get('audio_token_frames', 0)}**',
            f'- WAV produced: **{bool(metrics.get('wav_validated'))}**',
            f'- WAV path: `{metrics.get('wav_path') or 'not produced'}`',
            f'- Duration: **{metrics.get('duration_seconds', 'n/a')} seconds**',
            f'- Sample rate: **{metrics.get('sample_rate_hz', 'n/a')} Hz**',
            f'- Non-silent audio: **{bool(metrics.get('wav_validated') and metrics.get('rms', 0) > 1e-6)}**',
            f'- Exact failure: {metrics.get('error') or metrics.get('tokenizer_error') or 'None; generation and decode completed.'}',
            f'- If incomplete, last completed row index: **{metrics.get('completed_steps', 0)-1 if not metrics.get('generation_completed') else 'n/a'}**',
            '', 'One guarded generation attempt. The fixed seed makes the official sampling path reproducible; all sampling parameters are recorded in generation_config.json.', ''
        ]
        (RUN/'generation_diagnostics.md').write_text('\n'.join(short_report), encoding='utf-8')
        atomic_json(RUN/'generation_metrics.json', metrics)
        atomic_json(RUN/'generation_metadata.json', {
            'classification': STATUS, 'model': config['model'], 'model_revision': config['model_revision'],
            'audio_tokenizer': config['audio_tokenizer'], 'audio_tokenizer_revision': config['audio_tokenizer_revision'],
            'prompt_text': TEXT, 'language': LANGUAGE, 'seed': SEED, 'sampling': config['sampling'],
            'generation': config['generation'], 'prompt_shape': list(prompt.shape) if prompt is not None else None,
            'completed_autoregressive_steps': metrics.get('completed_steps', 0),
            'audio_token_ids_count': metrics.get('audio_token_ids_count', 0),
            'audio_token_frames': metrics.get('audio_token_frames', 0),
            'stop_reason': metrics.get('stop_reason'), 'generation_completed': metrics.get('generation_completed', False),
            'generated_text': metrics.get('generated_text'), 'wav_path': metrics.get('wav_path'),
            'error': metrics.get('error'), 'verified_hashes': (preflight_record or {}).get('verified_hashes'),
            'asset_hashes': (preflight_record or {}).get('asset_hashes')})
        if not (RUN/'audio_validation.json').exists():
            atomic_json(RUN/'audio_validation.json', {'valid': False, 'wav_exists': (RUN/'generated_audio.wav').is_file(),
                                                       'classification': STATUS, 'error': metrics.get('error')})
        timeline = {'created_at': config['created_at'], 'finished_at': stamp(), 'classification': STATUS,
                    'completed_steps': metrics.get('completed_steps', 0), 'generation_steps': metrics.get('generation_steps', []),
                    'milestones': {k: metrics.get(k) for k in ('backbone_loaded', 'fp32_text_head_loaded',
                        'audio_heads_loaded_count', 'embeddings_loaded', 'prefill_completed',
                        'first_audio_token_generated', 'generation_completed', 'tokenizer_v2_loaded',
                        'wav_decoded', 'wav_validated')},
                    'monitor_path': 'memory_psi_monitor.jsonl', 'recovery_path': 'recovery_monitor.json'}
        atomic_json(RUN/'generation_timeline.json', timeline)
        atomic_json(RUN/'integrity_report.json', integrity_after)
        integrity_lines = ['# Integrity report', '',
                           f"**Protected and historical evidence unchanged: {integrity_after.get('all_unchanged')}**", '',
                           '| Asset group | Path | SHA256 | Unchanged |', '|---|---|---|:---:|']
        for group, rows in integrity_after.get('groups', {}).items():
            for rel, row in rows.items():
                integrity_lines.append(f"| {group} | `{rel}` | `{row['sha256_after']}` | {row['unchanged']} |")
        for name, row in integrity_after.get('protected_assets', {}).items():
            integrity_lines.append(f"| protected | `{row['path']}` | `{row['sha256']}` | {row['unchanged']} |")
        for rel, row in integrity_after.get('runtime_assets', {}).items():
            integrity_lines.append(f"| runtime asset | `{rel}` | `{row['sha256_after']}` | {row['unchanged']} |")
        (RUN/'integrity_report.md').write_text('\n'.join(integrity_lines)+'\n', encoding='utf-8')
        write_generation_report(metrics, config, integrity_after or {})
        # Validate all JSON deliverables before returning.
        for p in (RUN/'generation_config.json', RUN/'generation_metrics.json', RUN/'generation_metadata.json',
                  RUN/'audio_validation.json', RUN/'generation_timeline.json', RUN/'preflight.json', RUN/'integrity_report.json'):
            json.loads(p.read_text())
        LOG.info('Final classification: %s; evidence directory: %s', STATUS, RUN)
    return 0 if STATUS == 'AUDIO_GENERATION_SUCCESS' else 2


if __name__ == '__main__':
    raise SystemExit(main())
