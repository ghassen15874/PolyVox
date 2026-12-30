#!/home/kali/.pyshare/environments/drama3-airllm/bin/python
"""M-Exp3E: real Q4_K_M backbone + independent FP32 text-head coexistence."""
from __future__ import annotations

import ctypes
import gc
import hashlib
import json
import os
import statistics
import subprocess
import sys
import threading
import time
import traceback
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

PROJECT = Path('/home/kali/Desktop/Drama3-AirLLM')
ROOT = PROJECT / 'experiments/moss_m_exp3e'
PYTHON = Path('/home/kali/.pyshare/environments/drama3-airllm/bin/python')
GGUF = PROJECT / 'experiments/moss_m_exp2/weights_v15/MOSS_TTS_v15_backbone_q4km.gguf'
BRIDGE = PROJECT / 'experiments/moss_m_exp2/bridge/libbackbone_bridge.so'
HEAD = PROJECT / 'experiments/moss_m_exp2/weights_v15/extracted/lm_heads/lm_head_text.npy'
FIXTURES = PROJECT / 'experiments/moss_m_exp3b/fixtures'
MIB = 1024 * 1024
EXPECTED_BYTES = 2550136832
EXPECTED_SHAPE = (155648, 4096)
MIN_START_MIB, MIN_ABORT_MIB = 5120.0, 3072.0
PSI_LIMIT, PSI_SUSTAIN_S = 5.0, 5.0
SWAP_LIMIT_MIB_10S = 128.0
SAMPLE_S, HOLD_S, RECOVERY_S = 0.5, 30.0, 60.0
FIXTURE_HASHES = {
    'short_en': '2b54ba95402d6227608a511d9b2ea9bce93e652cd7f3a0a4f767f7e6e327d873',
    'long_en': 'b7cf81de8cc89bb7640ac3be1f3ba71405359ffd82377f93b49feba4e840269e',
    'short_ar': '03a92c78f80f9d8777bb3963e34a48d1561b7f3319df5244e0f594dbc366d7e5',
    'long_ar': 'e93417e127461b71a18ecd8a5ea9fe8e1d289d561a59cf51586ecc877149511b',
    'tunisian_ar': 'f781be0c33fe66a8fbb7914e7a10b36c4cbdc794b614006d8617e148e52455a6',
}
EXPECTED_ASSETS = {
    'lm_head_fp16': '8aa716de6349980b0a550933afe5539ad24c1e17767760757aec0f7e702b4166',
    'drama3_engine': '50c9570ecd0a3cf6d28344353923fc47c09661fd5fd66f3709fbf010ee117642',
    'inference': 'e792743e5e9757221644d6b9cda0f021d233c027c74f2b518b4acd050c10374a',
    'dac_codec': 'da2c1f2d33e5332ee9d5661530cd77f09342215dd3d8d0c6f0ddfed7f09957c4',
    'backup_engine': '047b1be1964c36c59e64aac40e8fc3d2bfc17cce86558e3a123c6692a86b6157',
    'backbone_gguf': '4a80b1274ef2091046922c2f418de0adc9a032cff81dce2dcbd1534d8d1aabad',
    'backbone_bridge': 'ef5daae495b109a4000b40784665b15bc7a0a65c379f6244ee01799a173407b2',
}
ASSETS = {
    'lm_head_fp16': HEAD,
    'drama3_engine': PROJECT / 'src/drama3_optimized_engine.py',
    'inference': PROJECT / 'src/inference.py',
    'dac_codec': PROJECT / 'src/dac_codec.py',
    'backup_engine': PROJECT / 'experiments/exp23_1b4/promotion/drama3_optimized_engine.comb17_backup.py',
    'backbone_gguf': GGUF,
    'backbone_bridge': BRIDGE,
}


def stamp():
    return {'unix': time.time(), 'utc': datetime.now(timezone.utc).isoformat(),
            'local': datetime.now().astimezone().isoformat()}


def sha256(path: Path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * MIB), b''):
            h.update(block)
    return h.hexdigest()


def array_sha256(path: Path):
    import numpy as np
    arr = np.load(path, mmap_mode='r', allow_pickle=False)
    if not arr.flags.c_contiguous:
        arr = np.ascontiguousarray(arr)
    return hashlib.sha256(arr.tobytes(order='C')).hexdigest()


def write_json(path: Path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def meminfo():
    out = {}
    for line in Path('/proc/meminfo').read_text().splitlines():
        key, raw = line.split(':', 1)
        parts = raw.split()
        if parts and parts[0].isdigit():
            out[key + '_MiB'] = round(int(parts[0]) / 1024, 4) if len(parts) > 1 and parts[1] == 'kB' else int(parts[0])
    return out


def vmstat():
    keys = {'pswpin', 'pswpout', 'pgfault', 'pgmajfault', 'pgscan_kswapd', 'pgscan_direct',
            'pgsteal_kswapd', 'pgsteal_direct', 'allocstall', 'compact_stall', 'workingset_refault'}
    return {a[0]: int(a[1]) for line in Path('/proc/vmstat').read_text().splitlines()
            if len(a := line.split()) == 2 and a[0] in keys}


def psi():
    out = {}
    for line in Path('/proc/pressure/memory').read_text().splitlines():
        parts = line.split()
        out[parts[0]] = {k: float(v) if k.startswith('avg') else int(v)
                         for k, v in (x.split('=', 1) for x in parts[1:])}
    for kind in ('some', 'full'):
        if any(k not in out.get(kind, {}) for k in ('avg10', 'avg60', 'avg300', 'total')):
            raise RuntimeError('incomplete memory PSI data')
    return out


def gpu():
    p = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu',
                        '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=8)
    if p.returncode:
        raise RuntimeError('nvidia-smi failed: ' + p.stderr.strip())
    rows = []
    for line in p.stdout.strip().splitlines():
        a = [x.strip() for x in line.split(',')]
        rows.append({'name': a[0], 'total_MiB': int(a[1]), 'used_MiB': int(a[2]),
                     'free_MiB': int(a[3]), 'utilization_percent': int(a[4])})
    if len(rows) != 1:
        raise RuntimeError(f'expected one GPU, found {len(rows)}')
    return rows[0]


def self_memory():
    status = {}
    for line in Path('/proc/self/status').read_text().splitlines():
        if line.startswith(('VmRSS:', 'VmHWM:', 'VmSize:', 'Threads:')):
            k, v = line.split(':', 1)
            status[k] = v.strip()
    smaps = {}
    for line in Path('/proc/self/smaps_rollup').read_text().splitlines():
        if line.startswith(('Rss:', 'Pss:', 'Pss_Anon:', 'Pss_File:', 'Private_Clean:', 'Private_Dirty:', 'Anonymous:', 'Swap:')):
            k, v = line.split(':', 1)
            smaps[k] = round(int(v.split()[0]) / 1024, 3)
    return {'status': status, 'smaps_rollup_MiB': smaps}


def snapshot(label):
    return {'label': label, 'time': stamp(), 'meminfo': meminfo(), 'vmstat': vmstat(),
            'psi': psi(), 'gpu': gpu(), 'process': self_memory()}


class GuardSampler:
    def __init__(self, path: Path, guarded=True):
        self.path, self.guarded = path, guarded
        self.stop_event, self.trigger = threading.Event(), threading.Event()
        self.errors, self.reasons, self.rows = [], [], 0
        self.psi_since = None
        self.last_vm = vmstat()
        self.window = deque()
        self.started = time.monotonic()
        self.thread = threading.Thread(target=self.run, name='mexp3e-system-sampler', daemon=True)

    def start(self):
        self.thread.start()

    def run(self):
        due = time.monotonic()
        try:
            while not self.stop_event.is_set():
                if self.stop_event.wait(max(0, due - time.monotonic())):
                    break
                now = time.monotonic()
                m, v, p = meminfo(), vmstat(), psi()
                page_mib = os.sysconf('SC_PAGE_SIZE') / MIB
                swap_in = max(0, v['pswpin'] - self.last_vm['pswpin']) * page_mib
                swap_out = max(0, v['pswpout'] - self.last_vm['pswpout']) * page_mib
                self.window.append((now, swap_in, swap_out))
                while self.window and now - self.window[0][0] > 10:
                    self.window.popleft()
                win_in = sum(x[1] for x in self.window)
                win_out = sum(x[2] for x in self.window)
                full = p['full']['avg10']
                if self.guarded:
                    if m.get('MemAvailable_MiB', 0) < MIN_ABORT_MIB:
                        self.reasons.append(f'MemAvailable below {MIN_ABORT_MIB} MiB: {m.get("MemAvailable_MiB")}')
                        self.trigger.set()
                    if full >= PSI_LIMIT:
                        if self.psi_since is None:
                            self.psi_since = now
                        elif now - self.psi_since >= PSI_SUSTAIN_S:
                            self.reasons.append(f'PSI full avg10 >= {PSI_LIMIT}% sustained {now-self.psi_since:.3f}s; observed {full}%')
                            self.trigger.set()
                    else:
                        self.psi_since = None
                    if win_in + win_out >= SWAP_LIMIT_MIB_10S:
                        self.reasons.append(f'rolling 10s swap-in+out {win_in+win_out:.3f} MiB >= {SWAP_LIMIT_MIB_10S} MiB')
                        self.trigger.set()
                row = {'time': stamp(), 'elapsed_s': round(now - self.started, 3), 'meminfo': m,
                       'vmstat': v, 'psi': p, 'swap_delta_since_previous_sample_MiB': {'in': round(swap_in, 4), 'out': round(swap_out, 4)},
                       'swap_rolling_10s_MiB': {'in': round(win_in, 4), 'out': round(win_out, 4)},
                       'process': self_memory(), 'gpu': gpu()}
                with self.path.open('a') as f:
                    f.write(json.dumps(row, allow_nan=False) + '\n')
                    f.flush()
                self.rows += 1
                self.last_vm = v
                due = max(due + SAMPLE_S, now + 0.001)
        except BaseException as e:
            self.errors.append(type(e).__name__ + ': ' + str(e))
            self.reasons.append('sampler failure: ' + self.errors[-1])
            self.trigger.set()

    def check(self):
        if self.errors:
            raise RuntimeError('; '.join(self.errors))
        if self.trigger.is_set():
            raise MemoryError('; '.join(self.reasons))

    def stop(self):
        self.stop_event.set()
        self.thread.join(5)
        if self.thread.is_alive():
            self.errors.append('sampler thread did not stop within 5 seconds')
            self.trigger.set()


def configure_bridge():
    lib = ctypes.CDLL(str(BRIDGE))
    lib.bridge_create.argtypes = [ctypes.c_char_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
                                  ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
    lib.bridge_create.restype = ctypes.c_void_p
    lib.bridge_n_embd.argtypes = [ctypes.c_void_p]
    lib.bridge_n_embd.restype = ctypes.c_int32
    lib.bridge_n_vocab.argtypes = [ctypes.c_void_p]
    lib.bridge_n_vocab.restype = ctypes.c_int32
    lib.bridge_free.argtypes = [ctypes.c_void_p]
    lib.bridge_free.restype = None
    return lib


def topk(x, k):
    import numpy as np
    ix = np.argpartition(x, -k)[-k:]
    return [int(i) for i in ix[np.argsort(x[ix])[::-1]]]


def child_run():
    import numpy as np
    if Path(sys.executable).resolve() != PYTHON.resolve():
        raise RuntimeError('wrong Python interpreter: ' + sys.executable)
    env = {'timestamp': stamp(), 'python': sys.version, 'python_executable': sys.executable,
           'numpy': np.__version__, 'thread_env': {k: os.environ.get(k) for k in
           ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS')},
           'safety': {'sample_interval_s': SAMPLE_S, 'minimum_start_MemAvailable_MiB': MIN_START_MIB,
                      'minimum_abort_MemAvailable_MiB': MIN_ABORT_MIB, 'PSI_full_avg10_percent': PSI_LIMIT,
                      'PSI_sustained_seconds': PSI_SUSTAIN_S, 'rolling_10s_swap_in_plus_out_MiB': SWAP_LIMIT_MIB_10S,
                      'coexistence_hold_s': HOLD_S}, 'initial': snapshot('child_start')}
    write_json(ROOT / 'child_environment.json', env)
    start = env['initial']
    if start['meminfo']['MemAvailable_MiB'] < MIN_START_MIB:
        raise MemoryError('start requires at least 5120 MiB MemAvailable')
    if start['psi']['full']['avg10'] >= PSI_LIMIT:
        raise MemoryError('start PSI full avg10 already >=5%')
    expected_after_head = start['meminfo']['MemAvailable_MiB'] - EXPECTED_BYTES / MIB
    if expected_after_head < MIN_ABORT_MIB:
        raise MemoryError(f'projected MemAvailable after head {expected_after_head:.1f} MiB below 3072 MiB')
    if start['gpu']['free_MiB'] < 2600:
        raise MemoryError(f'GPU free memory below 2600 MiB: {start["gpu"]["free_MiB"]}')

    sampler = GuardSampler(ROOT / 'child_sampler.jsonl', True)
    sampler.start()
    lib = None
    handle = None
    fp32 = None
    fixture_rows = []
    outcome = {'backbone': {}, 'allocation': {}, 'hold': {}, 'projection': {}, 'teardown': {},
               'sampler': {}, 'status': 'running'}
    try:
        sampler.check()
        lib = configure_bridge()
        t0 = time.perf_counter()
        handle = lib.bridge_create(str(GGUF).encode(), 512, 64, 4, 16, -1, -1, 1)
        load_s = time.perf_counter() - t0
        if not handle:
            raise RuntimeError('bridge_create returned NULL')
        dims = {'n_embd': int(lib.bridge_n_embd(handle)), 'n_vocab': int(lib.bridge_n_vocab(handle))}
        gpu_loaded = gpu()
        post_load_mem = meminfo()
        post_load_psi = psi()
        outcome['backbone'] = {'loaded': True, 'load_seconds': round(load_s, 3), 'ngl': 16,
                               'n_ctx': 512, 'n_batch': 64, 'n_threads': 4, 'flash_attention': True,
                               'dimensions': dims, 'gpu_after_load': gpu_loaded,
                               'post_load_meminfo': post_load_mem, 'post_load_psi': post_load_psi,
                               'snapshot': snapshot('backbone_resident')}
        if dims != {'n_embd': 4096, 'n_vocab': 155648}:
            raise RuntimeError(f'unexpected backbone dimensions: {dims}')
        if post_load_mem.get('MemAvailable_MiB', 0) - EXPECTED_BYTES / MIB < MIN_ABORT_MIB:
            raise MemoryError('projected MemAvailable after FP32 allocation would fall below 3072 MiB with backbone resident')
        if post_load_psi.get('full', {}).get('avg10', 100) >= PSI_LIMIT:
            raise MemoryError('PSI full avg10 reached 5% or higher after backbone load; FP32 allocation withheld')
        sampler.check()

        source = np.load(HEAD, mmap_mode='r', allow_pickle=False)
        if source.shape != EXPECTED_SHAPE or source.dtype != np.float16:
            raise RuntimeError(f'invalid source head shape/dtype: {source.shape}/{source.dtype}')
        t0 = time.perf_counter()
        fp32 = np.array(source, dtype=np.float32, order='C', copy=True)
        conversion_ms = (time.perf_counter() - t0) * 1000
        del source
        if fp32.shape != EXPECTED_SHAPE or fp32.dtype != np.float32 or not fp32.flags.c_contiguous or fp32.nbytes != EXPECTED_BYTES:
            raise RuntimeError('FP32 head allocation failed shape/dtype/contiguity/size validation')
        outcome['allocation'] = {'completed': True, 'shape': list(fp32.shape), 'dtype': str(fp32.dtype),
                                 'c_contiguous': bool(fp32.flags.c_contiguous), 'nbytes': int(fp32.nbytes),
                                 'conversion_ms': round(conversion_ms, 3), 'event': stamp(),
                                 'process_memory': self_memory(), 'snapshot': snapshot('backbone_plus_fp32')}
        sampler.check()

        hold_start = time.monotonic()
        while time.monotonic() - hold_start < HOLD_S:
            sampler.check()
            time.sleep(0.05)
        sampler.check()
        outcome['hold'] = {'completed': True, 'target_seconds': HOLD_S,
                           'observed_seconds': round(time.monotonic() - hold_start, 3), 'event': stamp()}

        source = np.load(HEAD, mmap_mode='r', allow_pickle=False)
        outcome['projection'] = {'status': 'RUNNING', 'rows': []}
        for name in FIXTURE_HASHES:
            hidden_path = FIXTURES / f'{name}_hidden.npy'
            if array_sha256(hidden_path) != FIXTURE_HASHES[name]:
                raise RuntimeError(f'hidden-state fixture hash mismatch: {name}')
            hidden = np.load(hidden_path, mmap_mode='r', allow_pickle=False)
            if hidden.shape != (4, 4096) or hidden.dtype != np.float32:
                raise RuntimeError(f'invalid hidden-state fixture: {name} {hidden.shape}/{hidden.dtype}')
            for pos in range(4):
                sampler.check()
                h = np.asarray(hidden[pos], dtype=np.float32)
                ref = np.asarray(source @ h, dtype=np.float32)
                got = np.asarray(fp32 @ h, dtype=np.float32)
                if not np.isfinite(ref).all() or not np.isfinite(got).all():
                    raise RuntimeError(f'non-finite logits in {name} position {pos}')
                exact = bool(np.array_equal(ref, got))
                ref5, got5 = topk(ref, 5), topk(got, 5)
                ref10, got10 = topk(ref, 10), topk(got, 10)
                diff = got.astype(np.float64) - ref.astype(np.float64)
                fixture_rows.append({'fixture': name, 'position': pos, 'exact_vector_match': exact,
                                     'max_abs_error': float(np.max(np.abs(diff))),
                                     'mean_abs_error': float(np.mean(np.abs(diff))),
                                     'rms_error': float(np.sqrt(np.mean(diff * diff))),
                                     'top1_match': ref5[0] == got5[0], 'top5_full_overlap': ref5 == got5,
                                     'top10_full_overlap': ref10 == got10,
                                     'fp16_top5': ref5, 'fp32_top5': got5})
                outcome['projection']['rows'] = list(fixture_rows)
                del h, ref, got, diff
            del hidden
        del source
        sampler.check()
        outcome['projection'] = {'status': 'COMPLETED', 'fixture_count': len(FIXTURE_HASHES), 'hidden_state_count': len(fixture_rows),
                                 'rows': fixture_rows,
                                 'exact_vector_matches': sum(x['exact_vector_match'] for x in fixture_rows),
                                 'top1_matches': sum(x['top1_match'] for x in fixture_rows),
                                 'top5_full_overlaps': sum(x['top5_full_overlap'] for x in fixture_rows),
                                 'top10_full_overlaps': sum(x['top10_full_overlap'] for x in fixture_rows)}
        outcome['status'] = 'FULL_GO' if (outcome['hold']['completed'] and
            outcome['projection']['exact_vector_matches'] == 20 and outcome['projection']['top1_matches'] == 20 and
            outcome['projection']['top5_full_overlaps'] == 20 and outcome['projection']['top10_full_overlaps'] == 20) else 'PARTIAL_OR_MISMATCH'
    except BaseException as e:
        outcome['status'] = 'ABORTED'
        outcome['error'] = type(e).__name__ + ': ' + str(e)
        outcome['traceback'] = traceback.format_exc()
        outcome['guard_reasons'] = list(sampler.reasons)
        if outcome['projection'].get('status') == 'RUNNING':
            outcome['projection']['status'] = 'INCOMPLETE_GUARD_ABORT'
            outcome['projection']['withheld_aggregate'] = True
    finally:
        outcome['teardown']['before_release'] = stamp()
        fp32 = None
        gc.collect()
        outcome['teardown']['fp32_released'] = stamp()
        if handle and lib:
            t0 = time.perf_counter()
            lib.bridge_free(handle)
            outcome['teardown']['backbone_free_seconds'] = round(time.perf_counter() - t0, 3)
            outcome['teardown']['backbone_released'] = stamp()
            handle = None
        gc.collect()
        outcome['teardown']['after_release_snapshot'] = snapshot('child_after_release')
        sampler.stop()
        outcome['sampler'] = {'sample_count': sampler.rows, 'errors': sampler.errors, 'guard_reasons': sampler.reasons,
                              'triggered': sampler.trigger.is_set()}
        if sampler.errors or sampler.trigger.is_set():
            outcome['status'] = 'ABORTED'
        write_json(ROOT / 'child_results.json', outcome)
    return 0 if outcome['status'] == 'FULL_GO' else 2


def parent_run():
    if Path(sys.executable).resolve() != PYTHON.resolve():
        raise RuntimeError('wrong Python interpreter: ' + sys.executable)
    existing_outputs = [ROOT / name for name in ('child_environment.json', 'child_sampler.jsonl', 'child_results.json',
                       'child_process.json', 'recovery_timeline.jsonl', 'results.json', 'report_exp3e.md')]
    if any(p.exists() for p in existing_outputs):
        raise RuntimeError('M-Exp3E output artifacts already exist; refusing to overwrite')
    ROOT.mkdir(parents=True, exist_ok=True)
    before = {}
    for name, path in ASSETS.items():
        if not path.is_file():
            raise FileNotFoundError(path)
        digest = sha256(path)
        before[name] = {'path': str(path), 'size_bytes': path.stat().st_size, 'sha256': digest,
                        'expected_sha256': EXPECTED_ASSETS[name], 'matches_expected': digest == EXPECTED_ASSETS[name]}
    if not all(x['matches_expected'] for x in before.values()):
        write_json(ROOT / 'preflight_hashes.json', before)
        raise RuntimeError('preflight asset hash mismatch; no model loaded')
    fixture_before = {}
    for name, expected in FIXTURE_HASHES.items():
        path = FIXTURES / f'{name}_hidden.npy'
        actual = array_sha256(path)
        fixture_before[name] = {'path': str(path), 'file_sha256': sha256(path), 'array_content_sha256': actual,
                                'expected_array_content_sha256': expected, 'matches_expected': actual == expected}
    if not all(x['matches_expected'] for x in fixture_before.values()):
        write_json(ROOT / 'preflight_fixture_hashes.json', fixture_before)
        raise RuntimeError('fixture hash mismatch; no model loaded')
    write_json(ROOT / 'hash_verification_before.json', before)
    write_json(ROOT / 'fixture_hash_verification_before.json', fixture_before)
    baseline = snapshot('pre_child_baseline')
    if baseline['meminfo']['MemAvailable_MiB'] < MIN_START_MIB or baseline['psi']['full']['avg10'] >= PSI_LIMIT:
        write_json(ROOT / 'preflight_abort.json', {'snapshot': baseline, 'reason': 'start memory/PSI guard failed'})
        raise MemoryError('preflight start memory/PSI guard failed; no child launched')
    child_cmd = [str(PYTHON), str(Path(__file__).resolve()), '--child']
    child_env = os.environ.copy()
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS',
                'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        child_env[key] = '2'
    started = stamp()
    p = subprocess.run(child_cmd, cwd=str(PROJECT), env=child_env, capture_output=True, text=True)
    child = {'started': started, 'finished': stamp(), 'returncode': p.returncode,
             'stdout': p.stdout[-12000:], 'stderr': p.stderr[-12000:]}
    write_json(ROOT / 'child_process.json', child)
    recovery_rows = []
    recovery_start = time.monotonic()
    due = recovery_start
    while time.monotonic() - recovery_start < RECOVERY_S:
        now = time.monotonic()
        if now < due:
            time.sleep(due - now)
        recovery_rows.append(snapshot('recovery'))
        due = max(due + SAMPLE_S, time.monotonic() + 0.001)
    with (ROOT / 'recovery_timeline.jsonl').open('w') as f:
        for row in recovery_rows:
            f.write(json.dumps(row, allow_nan=False) + '\n')
    after = {}
    for name, path in ASSETS.items():
        digest = sha256(path)
        after[name] = {'path': str(path), 'size_bytes': path.stat().st_size, 'sha256': digest,
                       'expected_sha256': EXPECTED_ASSETS[name], 'matches_expected': digest == EXPECTED_ASSETS[name],
                       'unchanged_from_before': digest == before[name]['sha256']}
    fixture_after = {}
    for name in FIXTURE_HASHES:
        path = FIXTURES / f'{name}_hidden.npy'
        content_hash = array_sha256(path)
        file_hash = sha256(path)
        fixture_after[name] = {'file_sha256': file_hash, 'array_content_sha256': content_hash,
                               'unchanged_from_before': file_hash == fixture_before[name]['file_sha256'] and
                               content_hash == fixture_before[name]['array_content_sha256']}
    write_json(ROOT / 'hash_verification_after.json', after)
    write_json(ROOT / 'fixture_hash_verification_after.json', fixture_after)
    child_result_path = ROOT / 'child_results.json'
    child_result = json.loads(child_result_path.read_text()) if child_result_path.exists() else {'status': 'NO_CHILD_RESULT'}
    child_samples_path = ROOT / 'child_sampler.jsonl'
    child_samples = [json.loads(line) for line in child_samples_path.read_text().splitlines() if line.strip()] if child_samples_path.exists() else []
    if child_samples:
        psi_values = [x['psi']['full']['avg10'] for x in child_samples]
        available_values = [x['meminfo']['MemAvailable_MiB'] for x in child_samples]
        swap_values = [x['swap_rolling_10s_MiB']['in'] + x['swap_rolling_10s_MiB']['out'] for x in child_samples]
        above = [x for x in child_samples if x['psi']['full']['avg10'] >= PSI_LIMIT]
        child_result['system_monitor_summary'] = {
            'sample_count': len(child_samples), 'MemAvailable_min_MiB': min(available_values),
            'PSI_full_avg10_max_percent': max(psi_values), 'PSI_full_avg10_median_percent': round(statistics.median(psi_values), 4),
            'samples_at_or_above_PSI_limit': len(above),
            'PSI_limit_observed_elapsed_start_s': above[0]['elapsed_s'] if above else None,
            'PSI_limit_observed_elapsed_end_s': above[-1]['elapsed_s'] if above else None,
            'rolling_10s_swap_in_plus_out_max_MiB': max(swap_values)}
    av = [x['meminfo']['MemAvailable_MiB'] for x in recovery_rows]
    full = [x['psi']['full']['avg10'] for x in recovery_rows]
    baseline_mem = baseline['meminfo']['MemAvailable_MiB']
    recovery_summary = {'sample_count': len(recovery_rows),
                        'duration_s': round(recovery_rows[-1]['time']['unix'] - recovery_rows[0]['time']['unix'], 3) if len(recovery_rows) > 1 else 0,
                        'MemAvailable_MiB': {'median': round(statistics.median(av), 3), 'min': min(av), 'max': max(av)},
                        'PSI_full_avg10_percent': {'median': round(statistics.median(full), 4), 'max': max(full)},
                        'returned_to_baseline_MemAvailable_range': abs(statistics.median(av) - baseline_mem) <= max(512, baseline_mem * 0.05)}
    integrity = all(x['unchanged_from_before'] and x['matches_expected'] for x in after.values()) and all(x['unchanged_from_before'] for x in fixture_after.values())
    hold_ok = bool(child_result.get('hold', {}).get('completed'))
    projection = child_result.get('projection', {})
    parity_ok = all(projection.get(k) == 20 for k in ('exact_vector_matches', 'top1_matches', 'top5_full_overlaps', 'top10_full_overlaps'))
    coexist_ok = bool(child_result.get('backbone', {}).get('loaded') and child_result.get('allocation', {}).get('completed') and hold_ok)
    if p.returncode == 0 and coexist_ok and parity_ok and integrity and recovery_summary['sample_count'] >= 110 and recovery_summary['returned_to_baseline_MemAvailable_range']:
        decision = 'FULL_GO'
    elif child_result.get('status') == 'ABORTED':
        decision = 'ABORTED'
    elif not integrity:
        decision = 'INTEGRITY_FAILURE'
    else:
        decision = 'PARTIAL_OR_INCONCLUSIVE'
    results = {'experiment': 'M-Exp3E', 'decision': decision,
               'scope': {'single_child_process_for_backbone_and_fp32': True, 'ngl': 16, 'coexistence_hold_target_s': HOLD_S,
                         'recovery_target_s': RECOVERY_S, 'production_files_modified': False,
                         'previous_experiment_artifacts_modified': False, 'weights_or_bridge_modified': False,
                         'applications_or_services_stopped': False},
               'pre_child_baseline': baseline, 'child_process': child, 'child': child_result,
               'recovery': recovery_summary, 'integrity': {'all_protected_assets_unchanged': integrity,
                    'assets': after, 'fixtures': fixture_after},
               'gates': {'backbone_and_fp32_simultaneous_residency': coexist_ok, '30s_hold_completed': hold_ok,
                         '20_state_exact_parity': parity_ok, 'recovery_60s_and_baseline_range': recovery_summary['sample_count'] >= 110 and recovery_summary['returned_to_baseline_MemAvailable_range'],
                         'protected_integrity': integrity}}
    write_json(ROOT / 'results.json', results)
    proj_status = projection.get('status', 'NOT_COMPLETED')
    proj_line = (f'- Projection status: `{proj_status}`; exact vector matches: `{projection.get("exact_vector_matches", "not established")}/20`; Top-1: `{projection.get("top1_matches", "not established")}/20`; Top-5: `{projection.get("top5_full_overlaps", "not established")}/20`; Top-10: `{projection.get("top10_full_overlaps", "not established")}/20.'
                 if proj_status == 'COMPLETED' else f'- Projection status: `{proj_status}`; the PSI guard interrupted the projection stage, so aggregate FP16/FP32 parity is **not established**.')
    mon = child_result.get('system_monitor_summary', {})
    report = [f'# M-Exp3E — Real Backbone + FP32 LM Head Coexistence', '', f'**Decision: {decision}**', '',
              '## Experimental contract', '',
              '- One child process loaded the existing Q4_K_M backbone through the existing bridge at `ngl=16` and allocated a separate C-contiguous FP32 text head while the backbone remained resident.',
              '- The simultaneous-residency hold target was 30 seconds. If it passed, all 20 saved real hidden states were projected using FP16 and FP32 heads while both backbone and FP32 head remained resident.',
              '- The parent monitored system recovery for at least 60 seconds after child exit.',
              '- Guards: start MemAvailable >=5 GiB; abort below 3 GiB; PSI full avg10 >=5% sustained for 5 seconds; rolling 10-second swap-in plus swap-out >=128 MiB.', '',
              '## Results', '',
              f'- Backbone loaded: `{bool(child_result.get("backbone", {}).get("loaded"))}`; GPU after load: `{child_result.get("backbone", {}).get("gpu_after_load")}`.',
              f'- FP32 allocation completed: `{bool(child_result.get("allocation", {}).get("completed"))}`; bytes: `{child_result.get("allocation", {}).get("nbytes")}`; conversion: `{child_result.get("allocation", {}).get("conversion_ms")} ms`.',
              f'- 30-second hold completed: `{hold_ok}`; observed: `{child_result.get("hold", {}).get("observed_seconds")} s`.',
              proj_line,
              f'- During the child run: minimum MemAvailable `{mon.get("MemAvailable_min_MiB", "n/a")} MiB`; peak PSI full avg10 `{mon.get("PSI_full_avg10_max_percent", "n/a")}%`; rolling 10-second swap-in+out peak `{mon.get("rolling_10s_swap_in_plus_out_max_MiB", "n/a")} MiB`.',
              f'- PSI >=5% observations: `{mon.get("samples_at_or_above_PSI_limit", "n/a")}` samples, from `{mon.get("PSI_limit_observed_elapsed_start_s", "n/a")} s` to `{mon.get("PSI_limit_observed_elapsed_end_s", "n/a")} s` on the child elapsed clock.',
              f'- Recovery samples: `{recovery_summary["sample_count"]}` over `{recovery_summary["duration_s"]} s`; MemAvailable median: `{recovery_summary["MemAvailable_MiB"]["median"]} MiB`; baseline-range recovery: `{recovery_summary["returned_to_baseline_MemAvailable_range"]}`.',
              f'- Protected asset and fixture integrity: `{integrity}`.', '',
              '## Interpretation boundary', '',
              'A FULL_GO establishes simultaneous memory residency, sampled FP16/FP32 projection parity, and measured post-run recovery for this configuration. It does not establish full TTS correctness, speech quality, or production readiness.',
              'No M-Exp4 or production integration was started.', '', '## Artifacts', '',
              '- `exp3e_backbone_fp32_coexistence.py` — parent/child harness.', '- `child_environment.json`, `child_sampler.jsonl`, `child_results.json` — child evidence.',
              '- `recovery_timeline.jsonl` — post-child system monitoring.', '- `hash_verification_before.json`, `hash_verification_after.json` — protected asset hashes.',
              '- `fixture_hash_verification_before.json`, `fixture_hash_verification_after.json` — fixture integrity.', '- `results.json` — machine-readable decision.', '']
    (ROOT / 'report_exp3e.md').write_text('\n'.join(report))
    print(json.dumps({'decision': decision, 'report': str(ROOT / 'report_exp3e.md'), 'results': str(ROOT / 'results.json')}, ensure_ascii=False))
    return 0 if decision == 'FULL_GO' else 2


if __name__ == '__main__':
    try:
        code = child_run() if '--child' in sys.argv else parent_run()
    except BaseException as exc:
        if '--child' in sys.argv:
            ROOT.mkdir(parents=True, exist_ok=True)
            write_json(ROOT / 'child_results.json', {'status': 'ABORTED', 'error': type(exc).__name__ + ': ' + str(exc),
                                                       'traceback': traceback.format_exc()})
        else:
            print(type(exc).__name__ + ': ' + str(exc), file=sys.stderr)
            traceback.print_exc()
        code = 2
    raise SystemExit(code)
