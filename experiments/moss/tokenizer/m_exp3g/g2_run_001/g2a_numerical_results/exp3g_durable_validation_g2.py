#!/home/kali/.pyshare/environments/drama3-airllm/bin/python
"""M-Exp3G durable FP16/FP32 text-head validation.

Gate G1 is --offline-tests and uses synthetic JSON records only.  Gate G2 is
explicitly opt-in via --execute-real and is not run as part of G1.
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import json
import os
import platform
import resource
import statistics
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
ROOT = PROJECT / 'experiments/moss_m_exp3g/g2_run_001/g2a_numerical_results'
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
THREAD_KEYS = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
               'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS')
SCHEMA_VERSION = 1


def stamp() -> dict[str, Any]:
    return {'unix': time.time(), 'utc': datetime.now(timezone.utc).isoformat(),
            'local': datetime.now().astimezone().isoformat()}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * MIB), b''):
            h.update(block)
    return h.hexdigest()


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(',', ':'),
                      ensure_ascii=False, allow_nan=False).encode('utf-8')


def fsync_directory(path: Path) -> None:
    fd = os.open(str(path), os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_write_json(path: Path, value: Any) -> None:
    """Unique same-directory temp -> flush/fsync -> replace -> directory fsync."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f'.{path.name}.{os.getpid()}.{uuid.uuid4().hex}.',
                                    suffix='.tmp', dir=str(path.parent))
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
            f.write('\n')
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        fsync_directory(path.parent)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        finally:
            raise


def durable_append_jsonl(path: Path, value: Any) -> None:
    """Append one complete JSONL observation and fsync it before returning."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = canonical_bytes(value) + b'\n'
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        view = memoryview(payload)
        while view:
            written = os.write(fd, view)
            if written <= 0:
                raise OSError('short/zero write while appending durable JSONL')
            view = view[written:]
        os.fsync(fd)
    finally:
        os.close(fd)


def seal_state(record: dict[str, Any]) -> dict[str, Any]:
    out = dict(record)
    out.pop('record_sha256', None)
    out['record_sha256'] = hashlib.sha256(canonical_bytes(out)).hexdigest()
    return out


def validate_state(record: dict[str, Any], expected: dict[str, Any] | None = None) -> None:
    required = {
        'schema_version', 'run_id', 'fixture_id', 'hidden_state_index', 'global_state_index',
        'input_array_sha256', 'source_head_sha256', 'started_at', 'completed_at',
        'execution_duration_ms', 'fp16_duration_ms', 'fp32_duration_ms', 'numerics',
        'status', 'record_sha256'
    }
    missing = required - set(record)
    if missing:
        raise ValueError(f'state schema missing fields: {sorted(missing)}')
    if record['schema_version'] != SCHEMA_VERSION or record['status'] != 'COMPLETED':
        raise ValueError('state schema/status is not a committed COMPLETED record')
    if expected is not None:
        for key in ('fixture_id', 'hidden_state_index', 'global_state_index'):
            if record[key] != expected[key]:
                raise ValueError(f'state order mismatch for {key}')
    unsigned = dict(record)
    digest = unsigned.pop('record_sha256')
    actual = hashlib.sha256(canonical_bytes(unsigned)).hexdigest()
    if digest != actual:
        raise ValueError('state record_sha256 mismatch')
    numerics = record['numerics']
    for key in ('exact_vector_match', 'top1_match', 'top5_full_overlap', 'top10_full_overlap',
                'max_abs_error', 'mean_abs_error', 'rms_error', 'fp16_top5', 'fp32_top5'):
        if key not in numerics:
            raise ValueError(f'numerics schema missing {key}')


def validate_manifest(manifest: dict[str, Any]) -> None:
    required = {'schema_version', 'run_id', 'source_hashes', 'fixture_hashes', 'code_sha256',
                'interpreter', 'libraries', 'thread_configuration', 'expected_state_order',
                'safety_guards', 'committed_state_files', 'last_successful_global_state_index',
                'current_run_status'}
    missing = required - set(manifest)
    if missing:
        raise ValueError(f'manifest schema missing fields: {sorted(missing)}')
    if manifest['schema_version'] != SCHEMA_VERSION:
        raise ValueError('unsupported manifest schema version')
    for name, digest in manifest['source_hashes'].items():
        if not isinstance(digest, str) or len(digest) != 64:
            raise ValueError(f'invalid source hash: {name}')
    if not isinstance(manifest['expected_state_order'], list):
        raise ValueError('expected_state_order must be a list')
    if not isinstance(manifest['committed_state_files'], list):
        raise ValueError('committed_state_files must be a list')


def validate_abort(abort: dict[str, Any]) -> None:
    required = {'schema_version', 'run_id', 'exception_type', 'exception_message',
                'exact_exception', 'guard_name', 'guard_reason', 'guard_threshold',
                'observed_guard_measurements', 'wall_clock_timestamp', 'monotonic_timestamp',
                'last_successful_global_state_index', 'currently_executing',
                'latest_sampler_observation'}
    missing = required - set(abort)
    if missing:
        raise ValueError(f'abort schema missing fields: {sorted(missing)}')
    if abort['schema_version'] != SCHEMA_VERSION:
        raise ValueError('unsupported abort schema version')


def state_filename(global_index: int, fixture_id: str, hidden_index: int) -> str:
    return f'{global_index:02d}_{fixture_id}_{hidden_index:02d}.json'


class DurableRun:
    """Owns state commits and atomically reconstructible run metadata."""
    def __init__(self, run_dir: Path, manifest: dict[str, Any]):
        self.run_dir = run_dir
        self.states_dir = run_dir / 'states'
        self.started_dir = run_dir / 'started'
        self.states_dir.mkdir(parents=True, exist_ok=True)
        self.started_dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.manifest_path = run_dir / 'run_manifest.json'
        self.manifest = dict(manifest)
        self.manifest.setdefault('committed_state_files', [])
        self.manifest.setdefault('last_successful_global_state_index', -1)
        self.manifest.setdefault('current_run_status', 'PREFLIGHT')
        atomic_write_json(self.manifest_path, self.manifest)

    def update_manifest(self, **updates: Any) -> None:
        with self.lock:
            self.manifest.update(updates)
            self.manifest['manifest_updated_at'] = stamp()
            atomic_write_json(self.manifest_path, self.manifest)

    def mark_started(self, expected: dict[str, Any], started_at: dict[str, Any] | None = None) -> Path:
        with self.lock:
            idx = expected['global_state_index']
            final = self.states_dir / state_filename(idx, expected['fixture_id'], expected['hidden_state_index'])
            if final.exists():
                raise FileExistsError(f'state already committed: {final.name}')
            marker = self.started_dir / (final.stem + '.started.json')
            if marker.exists():
                raise FileExistsError(f'STARTED marker already exists; refusing duplicate/retry: {marker.name}')
            atomic_write_json(marker, {
                'schema_version': SCHEMA_VERSION, 'run_id': self.manifest['run_id'],
                **expected, 'status': 'STARTED', 'started_at': started_at or stamp(),
            })
            self.manifest['current_state'] = {**expected, 'status': 'STARTED', 'marker': str(marker.relative_to(self.run_dir))}
            self.manifest['current_run_status'] = 'PROJECTION_RUNNING'
            self.manifest['manifest_updated_at'] = stamp()
            atomic_write_json(self.manifest_path, self.manifest)
            return marker

    def commit_state(self, record: dict[str, Any], update_manifest: bool = True) -> Path:
        with self.lock:
            if (self.run_dir / 'abort.json').exists():
                raise RuntimeError('run has a durable abort record; refusing to commit an in-flight state')
            validate_state(record)
            idx = record['global_state_index']
            expected_next = self.manifest.get('last_successful_global_state_index', -1) + 1
            if idx != expected_next:
                raise ValueError(f'non-contiguous commit: got {idx}, expected {expected_next}')
            path = self.states_dir / state_filename(idx, record['fixture_id'], record['hidden_state_index'])
            if path.exists():
                raise FileExistsError(f'refusing duplicate committed state: {path.name}')
            atomic_write_json(path, record)
            marker = self.started_dir / (path.stem + '.started.json')
            marker.unlink(missing_ok=True)
            if marker.parent.exists():
                fsync_directory(marker.parent)
            if update_manifest:
                entry = {'global_state_index': idx, 'fixture_id': record['fixture_id'],
                         'hidden_state_index': record['hidden_state_index'],
                         'file': str(path.relative_to(self.run_dir)), 'sha256': sha256_file(path)}
                self.manifest['committed_state_files'] = list(self.manifest.get('committed_state_files', [])) + [entry]
                self.manifest['last_successful_global_state_index'] = idx
                self.manifest['current_state'] = None
                self.manifest['current_run_status'] = 'PROJECTION_RUNNING'
                self.manifest['manifest_updated_at'] = stamp()
                atomic_write_json(self.manifest_path, self.manifest)
            return path

    def write_abort(self, exc: BaseException, guard_name: str, threshold: Any,
                    measurements: dict[str, Any], current: dict[str, Any] | None,
                    latest_sampler: dict[str, Any] | None) -> Path:
        with self.lock:
            now = stamp()
            abort = {
                'schema_version': SCHEMA_VERSION, 'run_id': self.manifest['run_id'],
                'exception_type': type(exc).__name__, 'exception_message': str(exc),
                'exact_exception': ''.join(traceback.format_exception_only(type(exc), exc)).strip(),
                'guard_name': guard_name, 'guard_reason': str(exc), 'guard_threshold': threshold,
                'observed_guard_measurements': measurements,
                'wall_clock_timestamp': now, 'monotonic_timestamp': time.monotonic(),
                'last_successful_global_state_index': self.manifest.get('last_successful_global_state_index', -1),
                'currently_executing': current, 'latest_sampler_observation': latest_sampler,
            }
            path = self.run_dir / 'abort.json'
            atomic_write_json(path, abort)
            self.manifest['current_run_status'] = 'ABORTED'
            self.manifest['abort_file'] = 'abort.json'
            self.manifest['abort_timestamp'] = now
            self.manifest['manifest_updated_at'] = stamp()
            atomic_write_json(self.manifest_path, self.manifest)
            return path

    def recover(self, expected_order: list[dict[str, Any]]) -> dict[str, Any]:
        """Validate committed state files and rebuild only the contiguous prefix."""
        valid_by_index: dict[int, tuple[Path, dict[str, Any], str]] = {}
        errors: list[str] = []
        for expected in expected_order:
            idx = expected['global_state_index']
            path = self.states_dir / state_filename(idx, expected['fixture_id'], expected['hidden_state_index'])
            if not path.exists():
                continue
            try:
                record = json.loads(path.read_text(encoding='utf-8'))
                validate_state(record, expected)
                valid_by_index[idx] = (path, record, sha256_file(path))
            except Exception as exc:
                errors.append(f'{path.name}: {type(exc).__name__}: {exc}')
        contiguous: list[dict[str, Any]] = []
        last = -1
        for expected in expected_order:
            idx = expected['global_state_index']
            if idx not in valid_by_index:
                break
            path, record, digest = valid_by_index[idx]
            contiguous.append({'global_state_index': idx, 'fixture_id': record['fixture_id'],
                               'hidden_state_index': record['hidden_state_index'],
                               'file': str(path.relative_to(self.run_dir)), 'sha256': digest})
            last = idx
        beyond_gap = sorted(i for i in valid_by_index if i > last)
        result = {'committed_state_files': contiguous, 'last_successful_global_state_index': last,
                  'non_contiguous_valid_state_indices': beyond_gap, 'validation_errors': errors}
        with self.lock:
            self.manifest.update(result)
            self.manifest['manifest_reconstructed_at'] = stamp()
            if errors or beyond_gap:
                self.manifest['integrity_status'] = 'FAIL'
            else:
                self.manifest['integrity_status'] = 'PASS'
            if self.manifest.get('current_run_status') != 'ABORTED':
                self.manifest['current_run_status'] = 'RECOVERED_PARTIAL' if last + 1 < len(expected_order) else 'ALL_STATES_COMMITTED'
            atomic_write_json(self.manifest_path, self.manifest)
        return result


def expected_state_order() -> list[dict[str, Any]]:
    return [{'fixture_id': name, 'hidden_state_index': pos, 'global_state_index': i * 4 + pos}
            for i, name in enumerate(FIXTURE_HASHES) for pos in range(4)]


def synthetic_record(run_id: str, expected: dict[str, Any], source_hash: str = 'a' * 64,
                     input_hash: str = 'b' * 64, duration: float = 1.25) -> dict[str, Any]:
    started = stamp()
    completed = stamp()
    return seal_state({
        'schema_version': SCHEMA_VERSION, 'run_id': run_id,
        'fixture_id': expected['fixture_id'], 'hidden_state_index': expected['hidden_state_index'],
        'global_state_index': expected['global_state_index'], 'input_array_sha256': input_hash,
        'source_head_sha256': source_hash, 'started_at': started, 'completed_at': completed,
        'execution_duration_ms': duration, 'fp16_duration_ms': duration / 2,
        'fp32_duration_ms': duration / 2, 'numerics': {
            'exact_vector_match': True, 'max_abs_error': 0.0, 'mean_abs_error': 0.0,
            'rms_error': 0.0, 'top1_match': True, 'top5_full_overlap': True,
            'top10_full_overlap': True, 'fp16_top5': [9, 8, 7, 6, 5],
            'fp32_top5': [9, 8, 7, 6, 5]}, 'status': 'COMPLETED'
    })


def synthetic_manifest(run_id: str, order: list[dict[str, Any]]) -> dict[str, Any]:
    return {'schema_version': SCHEMA_VERSION, 'run_id': run_id, 'source_hashes': {'head': 'a' * 64},
            'fixture_hashes': {'synthetic': 'b' * 64}, 'code_sha256': sha256_file(Path(__file__).resolve()),
            'interpreter': {'executable': 'synthetic-python', 'version': 'synthetic'},
            'libraries': {'python_stdlib': 'synthetic-only', 'numpy': 'not-loaded-in-G1',
                          'blas_configuration': 'not-loaded-in-G1'},
            'thread_configuration': {k: '2' for k in THREAD_KEYS},
            'expected_state_order': order,
            'safety_guards': {'minimum_start_MemAvailable_MiB': MIN_START_MIB,
                              'minimum_abort_MemAvailable_MiB': MIN_ABORT_MIB,
                              'PSI_full_avg10_percent': PSI_LIMIT, 'PSI_sustained_seconds': PSI_SUSTAIN_S,
                              'rolling_10s_swap_in_plus_out_MiB': SWAP_LIMIT_MIB_10S},
            'committed_state_files': [], 'last_successful_global_state_index': -1,
            'current_run_status': 'PREFLIGHT'}


def offline_tests() -> dict[str, Any]:
    base = ROOT / 'offline_tests'
    base.mkdir(parents=True, exist_ok=True)
    base = base / ('run_' + uuid.uuid4().hex[:10])
    base.mkdir()
    order = [{'fixture_id': 'synthetic', 'hidden_state_index': i, 'global_state_index': i} for i in range(5)]
    results: list[dict[str, Any]] = []

    # A. Normal completion.
    a = base / 'A_normal_completion'
    run_a = DurableRun(a, synthetic_manifest('synthetic-A', order))
    for item in order[:3]:
        run_a.mark_started(item)
        run_a.commit_state(synthetic_record('synthetic-A', item))
    rec_a = run_a.recover(order)
    assert rec_a['last_successful_global_state_index'] == 2 and not rec_a['validation_errors']
    validate_manifest(json.loads((a / 'run_manifest.json').read_text()))
    results.append({'test': 'A_normal_completion', 'passed': True, 'committed': 3,
                    'last_successful_global_state_index': 2})

    # B. Simulate process death while a unique temp JSON file is only partly written.
    b = base / 'B_interrupted_temp_write'
    run_b = DurableRun(b, synthetic_manifest('synthetic-B', order))
    run_b.mark_started(order[0])
    (run_b.states_dir / '.000_synthetic_00.partial.tmp').write_text('{"status":"COMP', encoding='utf-8')
    rec_b = run_b.recover(order)
    assert rec_b['last_successful_global_state_index'] == -1
    assert not list(run_b.states_dir.glob('*.json'))
    results.append({'test': 'B_interrupted_temp_write', 'passed': True,
                    'temporary_files_counted_as_completed': 0, 'started_marker_preserved': True})

    # C. Crash after atomic state rename but before manifest update.
    c = base / 'C_rename_before_manifest'
    run_c = DurableRun(c, synthetic_manifest('synthetic-C', order))
    rec_c0 = synthetic_record('synthetic-C', order[0])
    atomic_write_json(run_c.states_dir / state_filename(0, 'synthetic', 0), rec_c0)
    assert run_c.manifest['last_successful_global_state_index'] == -1
    recovered_c = run_c.recover(order)
    assert recovered_c['last_successful_global_state_index'] == 0
    assert len(recovered_c['committed_state_files']) == 1
    results.append({'test': 'C_rename_before_manifest', 'passed': True,
                    'reconstructed_last_successful_global_state_index': 0})

    # D. Guard trigger: abort is durable immediately; in-flight STARTED remains incomplete.
    d = base / 'D_guard_trigger'
    run_d = DurableRun(d, synthetic_manifest('synthetic-D', order))
    for item in order[:2]:
        run_d.mark_started(item)
        run_d.commit_state(synthetic_record('synthetic-D', item))
    current = order[2]
    marker = run_d.mark_started(current)
    guard_exc = MemoryError('PSI full avg10 >= 5.0% sustained 5.0 seconds')
    abort_path = run_d.write_abort(guard_exc, 'memory_psi_full_avg10',
                                   {'threshold_percent': PSI_LIMIT, 'sustained_seconds': PSI_SUSTAIN_S},
                                   {'psi_full_avg10_percent': 5.4, 'MemAvailable_MiB': 8000},
                                   current, {'elapsed_s': 8.0, 'psi_full_avg10_percent': 5.4})
    abort = json.loads(abort_path.read_text())
    validate_abort(abort)
    durable_append_jsonl(d / 'sampler.jsonl', {'elapsed_s': 1.0, 'psi_full_avg10_percent': 5.4})
    assert len((d / 'sampler.jsonl').read_text().splitlines()) == 1
    assert abort['last_successful_global_state_index'] == 1
    assert marker.exists() and not (run_d.states_dir / state_filename(2, 'synthetic', 2)).exists()
    results.append({'test': 'D_guard_trigger', 'passed': True, 'abort_committed': True,
                    'inflight_state_incomplete': True, 'previous_states_readable': 2})

    # E. Restart/recovery: contiguous prefix only; no silent skip or duplicate.
    e = base / 'E_restart_recovery'
    run_e = DurableRun(e, synthetic_manifest('synthetic-E', order))
    for item in order[:2]:
        run_e.mark_started(item)
        run_e.commit_state(synthetic_record('synthetic-E', item))
    run_e.mark_started(order[2])
    recovered_e = run_e.recover(order)
    assert recovered_e['last_successful_global_state_index'] == 1
    try:
        run_e.commit_state(synthetic_record('synthetic-E', order[1]))
        raise AssertionError('duplicate state commit unexpectedly accepted')
    except ValueError:
        pass
    # A valid later file beyond a missing state is reported as a gap, not accepted as contiguous.
    orphan = synthetic_record('synthetic-E', order[3])
    atomic_write_json(run_e.states_dir / state_filename(3, 'synthetic', 3), orphan)
    gap = run_e.recover(order)
    assert gap['last_successful_global_state_index'] == 1
    assert gap['non_contiguous_valid_state_indices'] == [3]
    results.append({'test': 'E_restart_recovery', 'passed': True,
                    'last_successful_global_state_index': 1,
                    'non_contiguous_orphan_reported': gap['non_contiguous_valid_state_indices']})

    # F. Integrity: schema/hash tampering rejected; .tmp and STARTED never count.
    f = base / 'F_integrity'
    run_f = DurableRun(f, synthetic_manifest('synthetic-F', order))
    bad = synthetic_record('synthetic-F', order[0])
    bad['numerics']['max_abs_error'] = 123.0  # invalidate sealed record digest
    atomic_write_json(run_f.states_dir / state_filename(0, 'synthetic', 0), bad)
    (run_f.states_dir / '000_synthetic_00.json.tmp').write_text('{}', encoding='utf-8')
    run_f.mark_started(order[1])
    integrity_f = run_f.recover(order)
    assert integrity_f['last_successful_global_state_index'] == -1
    assert integrity_f['validation_errors'] and integrity_f['non_contiguous_valid_state_indices'] == []
    results.append({'test': 'F_integrity', 'passed': True,
                    'tampered_record_rejected': True, 'temporary_and_started_excluded': True})

    # Durable examples requested by the experiment contract.
    examples = base / 'examples'
    examples.mkdir()
    example_state = json.loads((a / 'states' / state_filename(0, 'synthetic', 0)).read_text())
    example_manifest = json.loads((a / 'run_manifest.json').read_text())
    example_abort = json.loads((d / 'abort.json').read_text())
    atomic_write_json(examples / 'synthetic_state_completed.json', example_state)
    atomic_write_json(examples / 'example_run_manifest.json', example_manifest)
    atomic_write_json(examples / 'example_abort.json', example_abort)
    report = {'suite': 'M-Exp3G G1 synthetic offline fault injection',
              'executed_at': stamp(), 'model_loaded': False, 'cuda_initialized': False,
              'fp32_head_allocated': False, 'real_fixtures_read': False,
              'numpy_imported_during_offline_tests': 'numpy' in sys.modules,
              'torch_imported_during_offline_tests': 'torch' in sys.modules,
              'tests': results, 'all_passed': all(x['passed'] for x in results)}
    assert not report['numpy_imported_during_offline_tests'] and not report['torch_imported_during_offline_tests']
    atomic_write_json(base / 'offline_test_results.json', report)
    atomic_write_json(ROOT / 'offline_tests' / 'latest_run.json',
                      {'run_directory': str(base.relative_to(ROOT)), 'all_passed': report['all_passed']})
    return report


def numpy_array_sha256(array: Any) -> str:
    import numpy as np
    arr = np.asarray(array)
    if not arr.flags.c_contiguous:
        arr = np.ascontiguousarray(arr)
    return hashlib.sha256(arr.tobytes(order='C')).hexdigest()


def numpy_file_array_sha256(path: Path) -> str:
    import numpy as np
    arr = np.load(path, mmap_mode='r', allow_pickle=False)
    return numpy_array_sha256(arr)


def expected_fixture_manifest() -> dict[str, Any]:
    result = {}
    for name, expected in FIXTURE_HASHES.items():
        path = FIXTURES / f'{name}_hidden.npy'
        file_hash = sha256_file(path)
        array_hash = numpy_file_array_sha256(path)
        if array_hash != expected:
            raise RuntimeError(f'fixture payload hash mismatch: {name}: {array_hash}')
        result[name] = {'path': str(path), 'file_sha256': file_hash,
                        'array_content_sha256': array_hash, 'expected_array_sha256': expected}
    return result


def verify_protected_assets() -> dict[str, Any]:
    results = {}
    for name, path in ASSETS.items():
        actual = sha256_file(path)
        results[name] = {'path': str(path), 'size_bytes': path.stat().st_size,
                         'sha256': actual, 'expected_sha256': EXPECTED_ASSETS[name],
                         'matches_expected': actual == EXPECTED_ASSETS[name]}
    if not all(x['matches_expected'] for x in results.values()):
        raise RuntimeError('protected asset hash mismatch: ' + ', '.join(k for k,v in results.items() if not v['matches_expected']))
    return results


def verify_integrity_baseline() -> dict[str, Any]:
    before = json.loads((ROOT / 'integrity_before.json').read_text())
    groups: dict[str, Any] = {}
    for group in ('mexp3e_evidence', 'mexp3f_evidence', 'mexp3b_fixtures_reports_and_results'):
        groups[group] = {}
        for rel, expected in before[group].items():
            path = PROJECT / rel
            actual = sha256_file(path)
            groups[group][rel] = {'sha256_before': expected['sha256'], 'sha256_after': actual,
                                  'unchanged': actual == expected['sha256']}
    protected = verify_protected_assets()
    baseline_protected = {row['path']: row for row in before['protected_assets'].values()}
    for name, row in protected.items():
        rel = str(Path(row['path']).resolve().relative_to(PROJECT.resolve()))
        row['unchanged_from_before'] = row['sha256'] == baseline_protected[rel]['sha256']
    ok = (all(x['unchanged'] for g in groups.values() for x in g.values()) and
          all(x['matches_expected'] and x['unchanged_from_before'] for x in protected.values()))
    return {'groups': groups, 'protected_assets': protected, 'all_unchanged': ok}


def meminfo() -> dict[str, float]:
    out = {}
    for line in Path('/proc/meminfo').read_text().splitlines():
        key, raw = line.split(':', 1)
        parts = raw.split()
        if parts and parts[0].isdigit():
            out[key + '_MiB'] = round(int(parts[0]) / 1024, 4) if len(parts) > 1 and parts[1] == 'kB' else float(parts[0])
    return out


def vmstat() -> dict[str, int]:
    keys = {'pswpin', 'pswpout', 'pgfault', 'pgmajfault', 'pgscan_kswapd', 'pgscan_direct',
            'pgsteal_kswapd', 'pgsteal_direct', 'allocstall', 'compact_stall', 'workingset_refault'}
    return {a[0]: int(a[1]) for line in Path('/proc/vmstat').read_text().splitlines()
            if len(a := line.split()) == 2 and a[0] in keys}


def psi() -> dict[str, Any]:
    out = {}
    for line in Path('/proc/pressure/memory').read_text().splitlines():
        parts = line.split()
        out[parts[0]] = {k: float(v) if k.startswith('avg') else int(v)
                         for k, v in (x.split('=', 1) for x in parts[1:])}
    for kind in ('some', 'full'):
        if any(k not in out.get(kind, {}) for k in ('avg10', 'avg60', 'avg300', 'total')):
            raise RuntimeError('incomplete memory PSI data')
    return out


def gpu() -> dict[str, Any]:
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


def process_metrics() -> dict[str, Any]:
    stat_fields = Path('/proc/self/stat').read_text().split()
    io = {}
    for line in Path('/proc/self/io').read_text().splitlines():
        k, v = line.split(':', 1)
        io[k] = int(v.strip())
    status = {}
    for line in Path('/proc/self/status').read_text().splitlines():
        if line.startswith(('VmRSS:', 'VmHWM:', 'VmSize:', 'Threads:')):
            k, v = line.split(':', 1)
            status[k] = v.strip()
    smaps = {}
    for line in Path('/proc/self/smaps_rollup').read_text().splitlines():
        if line.startswith(('Rss:', 'Pss:', 'Pss_Anon:', 'Pss_File:', 'Private_Clean:',
                            'Private_Dirty:', 'Anonymous:', 'Swap:')):
            k, v = line.split(':', 1)
            smaps[k] = round(int(v.split()[0]) / 1024, 3)
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return {'status': status, 'smaps_rollup_MiB': smaps,
            'proc_stat_minflt': int(stat_fields[9]), 'proc_stat_majflt': int(stat_fields[11]),
            'proc_io': io, 'getrusage': {'utime_s': usage.ru_utime, 'stime_s': usage.ru_stime,
                'maxrss_platform_units': usage.ru_maxrss, 'minor_faults': usage.ru_minflt,
                'major_faults': usage.ru_majflt, 'inblock': usage.ru_inblock, 'oublock': usage.ru_oublock}}


def snapshot(label: str) -> dict[str, Any]:
    return {'label': label, 'time': stamp(), 'monotonic': time.monotonic(),
            'meminfo': meminfo(), 'vmstat': vmstat(), 'psi': psi(), 'gpu': gpu(),
            'process': process_metrics()}


class GuardSampler:
    def __init__(self, run: DurableRun, path: Path, current_state: callable,
                 guarded: bool = True):
        self.run, self.path, self.current_state, self.guarded = run, path, current_state, guarded
        self.stop_event, self.trigger = threading.Event(), threading.Event()
        self.errors: list[str] = []
        self.reasons: list[str] = []
        self.rows = 0
        self.psi_since: float | None = None
        self.last_vm = vmstat()
        self.window: deque[tuple[float, float, float]] = deque()
        self.latest: dict[str, Any] | None = None
        self.started = time.monotonic()
        self.thread = threading.Thread(target=self._run, name='mexp3g-durable-sampler', daemon=True)

    def start(self) -> None:
        self.thread.start()

    def _run(self) -> None:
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
                row = {'time': stamp(), 'elapsed_s': round(now - self.started, 3),
                       'meminfo': m, 'vmstat': v, 'psi': p,
                       'swap_delta_since_previous_sample_MiB': {'in': round(swap_in, 4), 'out': round(swap_out, 4)},
                       'swap_rolling_10s_MiB': {'in': round(win_in, 4), 'out': round(win_out, 4)},
                       'process': process_metrics(), 'gpu': gpu()}
                self.latest = row
                durable_append_jsonl(self.path, row)
                self.rows += 1
                self.last_vm = v
                if self.guarded:
                    reason = None
                    guard = None
                    threshold: Any = None
                    if m.get('MemAvailable_MiB', 0) < MIN_ABORT_MIB:
                        guard, threshold = 'MemAvailable_MiB', {'minimum_MiB': MIN_ABORT_MIB}
                        reason = f'MemAvailable below {MIN_ABORT_MIB} MiB: {m.get("MemAvailable_MiB")}'
                    full = p['full']['avg10']
                    if full >= PSI_LIMIT:
                        if self.psi_since is None:
                            self.psi_since = now
                        elif now - self.psi_since >= PSI_SUSTAIN_S:
                            guard, threshold = 'memory_psi_full_avg10', {'minimum_percent': PSI_LIMIT,
                                'sustained_seconds': PSI_SUSTAIN_S}
                            reason = f'PSI full avg10 >= {PSI_LIMIT}% sustained {now-self.psi_since:.3f}s; observed {full}%'
                    else:
                        self.psi_since = None
                    if win_in + win_out >= SWAP_LIMIT_MIB_10S:
                        guard, threshold = 'rolling_swap_10s', {'maximum_in_plus_out_MiB': SWAP_LIMIT_MIB_10S}
                        reason = f'rolling 10s swap-in+out {win_in+win_out:.3f} MiB >= {SWAP_LIMIT_MIB_10S} MiB'
                    if reason:
                        self.reasons.append(reason)
                        self.trigger.set()
                        exc = MemoryError(reason)
                        self.run.write_abort(exc, guard or 'unknown_guard', threshold,
                            {'MemAvailable_MiB': m.get('MemAvailable_MiB'),
                             'psi_full_avg10_percent': p['full']['avg10'],
                             'swap_rolling_10s_MiB': {'in': win_in, 'out': win_out}},
                            self.current_state(), row)
                        break
                due = max(due + SAMPLE_S, now + 0.001)
        except BaseException as exc:
            self.errors.append(type(exc).__name__ + ': ' + str(exc))
            self.reasons.append('sampler failure (fail-closed): ' + self.errors[-1])
            self.trigger.set()
            try:
                self.run.write_abort(exc, 'sampler_failure', {'sampler_must_remain_healthy': True},
                    {'errors': self.errors}, self.current_state(), self.latest)
            except BaseException as persist_exc:
                self.errors.append('abort persistence failure: ' + repr(persist_exc))

    def check(self) -> None:
        if self.errors:
            raise RuntimeError('; '.join(self.errors))
        if self.trigger.is_set():
            raise MemoryError('; '.join(self.reasons))

    def stop(self) -> None:
        self.stop_event.set()
        self.thread.join(5)
        if self.thread.is_alive():
            exc = RuntimeError('sampler thread did not stop within 5 seconds')
            self.errors.append(str(exc))
            self.trigger.set()
            self.run.write_abort(exc, 'sampler_shutdown_timeout', {'join_timeout_s': 5},
                                 {}, self.current_state(), self.latest)


def topk(x: Any, k: int) -> list[int]:
    import numpy as np
    ix = np.argpartition(x, -k)[-k:]
    return [int(i) for i in ix[np.argsort(x[ix])[::-1]]]


def numpy_environment() -> dict[str, Any]:
    import contextlib
    import io
    import numpy as np
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        np.show_config()
    return {'numpy_version': np.__version__, 'blas_configuration': buf.getvalue(),
            'thread_configuration': {k: os.environ.get(k) for k in THREAD_KEYS}}


def configure_bridge() -> Any:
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


def write_g2_report(run_dir: Path, preflight: dict[str, Any], final_verification: dict[str, Any],
                    hold_seconds: float | None) -> dict[str, Any]:
    """Summarize only validated committed states and durable telemetry."""
    states_dir = run_dir / 'states'
    state_records = []
    for path in sorted(states_dir.glob('*.json')):
        try:
            record = json.loads(path.read_text(encoding='utf-8'))
            validate_state(record)
            state_records.append(record)
        except Exception:
            continue
    state_records.sort(key=lambda x: x['global_state_index'])
    sampler_path = run_dir / 'sampler.jsonl'
    sampler_rows = [json.loads(x) for x in sampler_path.read_text().splitlines() if x.strip()] if sampler_path.exists() else []
    recovery_path = run_dir / 'recovery_timeline.jsonl'
    recovery_rows = [json.loads(x) for x in recovery_path.read_text().splitlines() if x.strip()] if recovery_path.exists() else []
    abort_path = run_dir / 'abort.json'
    abort = json.loads(abort_path.read_text()) if abort_path.exists() else None
    recovery = final_verification.get('state_recovery', {})
    state_files_integrity_ok = not recovery.get('validation_errors') and not recovery.get('non_contiguous_valid_state_indices')
    integrity_ok = bool(final_verification.get('integrity_after', {}).get('all_unchanged') and
                        final_verification.get('fixtures_unchanged') and state_files_integrity_ok)
    state_count = len(state_records)
    exact = sum(bool(x['numerics']['exact_vector_match']) for x in state_records)
    top1 = sum(bool(x['numerics']['top1_match']) for x in state_records)
    top5 = sum(bool(x['numerics']['top5_full_overlap']) for x in state_records)
    top10 = sum(bool(x['numerics']['top10_full_overlap']) for x in state_records)
    fp16_times = [float(x['fp16_duration_ms']) for x in state_records]
    fp32_times = [float(x['fp32_duration_ms']) for x in state_records]
    speedups = [a / b for a, b in zip(fp16_times, fp32_times) if b > 0]
    aggregate_speedup = sum(fp16_times) / sum(fp32_times) if sum(fp32_times) else None
    max_abs = max((float(x['numerics']['max_abs_error']) for x in state_records), default=None)
    max_mean = max((float(x['numerics']['mean_abs_error']) for x in state_records), default=None)
    max_rms = max((float(x['numerics']['rms_error']) for x in state_records), default=None)
    interrupted = len(list((run_dir / 'started').glob('*.started.json')))
    mem_values = [x['meminfo']['MemAvailable_MiB'] for x in sampler_rows if 'meminfo' in x]
    psi_values = [x['psi']['full']['avg10'] for x in sampler_rows if 'psi' in x]
    swap_values = [x['swap_rolling_10s_MiB']['in'] + x['swap_rolling_10s_MiB']['out']
                   for x in sampler_rows if 'swap_rolling_10s_MiB' in x]
    recovery_mem = [x['meminfo']['MemAvailable_MiB'] for x in recovery_rows if 'meminfo' in x]
    recovery_psi = [x['psi']['full']['avg10'] for x in recovery_rows if 'psi' in x]
    guard_abort = bool(abort and abort.get('guard_name') not in ('execution_exception',))
    parity_all = (state_count == 20 and exact == 20 and top1 == 20 and top5 == 20 and top10 == 20)
    recovery_duration = (recovery_rows[-1]['time']['unix'] - recovery_rows[0]['time']['unix']) if len(recovery_rows) > 1 else 0.0
    recovery_ok = len(recovery_rows) >= 110 and recovery_duration >= RECOVERY_S - SAMPLE_S
    state_integrity_ok = (not recovery.get('validation_errors') and
                          not recovery.get('non_contiguous_valid_state_indices') and
                          recovery.get('last_successful_global_state_index') == 19)
    if not integrity_ok:
        decision = 'INTEGRITY_FAILURE'
    elif guard_abort:
        decision = 'SAFETY_ABORT'
    elif parity_all and interrupted == 0 and state_integrity_ok and hold_seconds is not None and hold_seconds >= HOLD_S and recovery_ok:
        decision = 'FULL_NUMERICAL_GO'
    else:
        decision = 'PARTIAL_NUMERICAL_RESULT'
    lines = [
        '# M-Exp3G — Durable Numerical Validation', '', f'**Final decision: `{decision}`**', '',
        '## Execution summary', '',
        f'- Completed committed states: **{state_count}/20**.',
        f'- Interrupted STARTED states: **{interrupted}**.',
        f'- Simultaneous-residency hold: `{hold_seconds if hold_seconds is not None else "not completed"}` seconds (target {HOLD_S}).',
        f'- FP16/FP32 aggregate speedup (sum FP16 ms / sum FP32 ms): `{aggregate_speedup}`.',
        f'- Median per-state speedup: `{statistics.median(speedups) if speedups else None}`.',
        f'- Exact vector parity: `{exact}/{state_count}`; Top-1: `{top1}/{state_count}`; Top-5 full overlap: `{top5}/{state_count}`; Top-10 full overlap: `{top10}/{state_count}`.',
        f'- Maximum absolute / mean absolute / RMS errors: `{max_abs}` / `{max_mean}` / `{max_rms}`.', '',
        '## Per-state timing', '',
        '| Global index | Fixture | State | FP16 ms | FP32 ms | Speedup | Exact | Top-1 | Top-5 | Top-10 |',
        '|---:|---|---:|---:|---:|---:|:---:|:---:|:---:|:---:|'
    ]
    for row in state_records:
        n = row['numerics']
        ratio = row['fp16_duration_ms'] / row['fp32_duration_ms'] if row['fp32_duration_ms'] else None
        lines.append(f"| {row['global_state_index']} | {row['fixture_id']} | {row['hidden_state_index']} | "
                     f"{row['fp16_duration_ms']:.3f} | {row['fp32_duration_ms']:.3f} | {ratio:.3f} | "
                     f"{n['exact_vector_match']} | {n['top1_match']} | {n['top5_full_overlap']} | {n['top10_full_overlap']} |")
    lines += ['', '## Memory, PSI, and swap timeline', '',
        f'- Sampler observations: `{len(sampler_rows)}`; minimum MemAvailable: `{min(mem_values) if mem_values else None} MiB`.',
        f'- Maximum memory PSI full avg10: `{max(psi_values) if psi_values else None}%`.',
        f'- Maximum rolling 10-second swap-in + swap-out: `{max(swap_values) if swap_values else None} MiB`.',
        f'- Guard abort: `{abort is not None}`; details: `{abort.get("guard_reason") if abort else "none"}`.', '',
        '## Recovery behavior', '',
        f'- Recovery observations: `{len(recovery_rows)}`.',
        f'- Recovery observed span: `{recovery_duration:.3f}` seconds (target {RECOVERY_S} seconds).',
        f'- Recovery MemAvailable min/median/max: `{min(recovery_mem) if recovery_mem else None}` / '
        f'`{statistics.median(recovery_mem) if recovery_mem else None}` / `{max(recovery_mem) if recovery_mem else None} MiB`.',
        f'- Recovery PSI full avg10 min/max: `{min(recovery_psi) if recovery_psi else None}%` / '
        f'`{max(recovery_psi) if recovery_psi else None}%`.', '',
        '## Integrity', '',
        f'- Preflight integrity: `{preflight.get("integrity_before", {}).get("all_unchanged")}`.',
        f'- Post-run protected integrity: `{final_verification.get("integrity_after", {}).get("all_unchanged")}`.',
        f'- All five fixture payload/file hashes unchanged: `{final_verification.get("fixtures_unchanged")}`.',
        f'- Contiguous committed-state recovery: `{state_integrity_ok}`; last successful global index: `{recovery.get("last_successful_global_state_index")}`.', '',
        '## Interpretation boundary', '',
        'This report evaluates numerical projection parity for the saved real hidden states and the tested resident configuration only. It does not establish full MOSS-TTS generation correctness, speech quality, Arabic/Tunisian quality, or production readiness.',
        'No M-Exp4 or production integration is authorized or performed.', '',
        f'Run evidence directory: `{run_dir}`.', '']
    report_path = ROOT / 'report_exp3g.md'
    report_path.write_text('\n'.join(lines), encoding='utf-8')
    return {'decision': decision, 'report_path': str(report_path), 'completed_states': state_count,
            'interrupted_states': interrupted, 'exact_vector_matches': exact,
            'top1_matches': top1, 'top5_matches': top5, 'top10_matches': top10}


def build_real_manifest(run_id: str, fixture_manifest: dict[str, Any], asset_hashes: dict[str, Any]) -> dict[str, Any]:
    import numpy as np
    return {'schema_version': SCHEMA_VERSION, 'run_id': run_id, 'created_at': stamp(),
            'source_hashes': {name: row['sha256'] for name, row in asset_hashes.items()},
            'fixture_hashes': fixture_manifest,
            'code_sha256': sha256_file(Path(__file__).resolve()),
            'interpreter': {'executable': sys.executable, 'version': sys.version,
                            'platform': platform.platform()},
            'libraries': numpy_environment(), 'thread_configuration': {k: os.environ.get(k) for k in THREAD_KEYS},
            'expected_state_order': expected_state_order(),
            'safety_guards': {'sample_interval_s': SAMPLE_S,
                'minimum_start_MemAvailable_MiB': MIN_START_MIB,
                'minimum_abort_MemAvailable_MiB': MIN_ABORT_MIB,
                'PSI_full_avg10_percent': PSI_LIMIT, 'PSI_sustained_seconds': PSI_SUSTAIN_S,
                'rolling_10s_swap_in_plus_out_MiB': SWAP_LIMIT_MIB_10S,
                'coexistence_hold_s': HOLD_S, 'recovery_s': RECOVERY_S},
            'configuration': {'backbone_quantization': 'Q4_K_M', 'ngl': 16,
                'n_ctx': 512, 'n_batch': 64, 'n_threads': 4, 'flash_attention': True,
                'fp16_head_shape': list(EXPECTED_SHAPE), 'fp32_head_shape': list(EXPECTED_SHAPE),
                'fp32_conversion': 'np.array(source, dtype=np.float32, order="C", copy=True)',
                'matrix_orientation': 'unchanged from M-Exp3E: [vocab, hidden] @ [hidden]'},
            'committed_state_files': [], 'last_successful_global_state_index': -1,
            'current_run_status': 'PREFLIGHT'}


def run_real() -> int:
    """G2 implementation. Deliberately never invoked by the G1 test command."""
    import numpy as np
    if Path(sys.executable).resolve() != PYTHON.resolve():
        raise RuntimeError('wrong Python interpreter: ' + sys.executable)
    integrity_before = verify_integrity_baseline()
    if not integrity_before['all_unchanged']:
        raise RuntimeError('preflight integrity check failed')
    assets_before = verify_protected_assets()
    fixtures_before = expected_fixture_manifest()
    run_id = str(uuid.uuid4())
    run_dir = ROOT / 'runs' / run_id
    if run_dir.exists():
        raise FileExistsError(run_dir)
    run = DurableRun(run_dir, build_real_manifest(run_id, fixtures_before, assets_before))
    baseline = snapshot('preflight_baseline')
    atomic_write_json(run_dir / 'preflight.json', {'baseline': baseline,
        'integrity_before': integrity_before, 'protected_assets_before': assets_before,
        'fixtures_before': fixtures_before})
    preflight_failure: tuple[str, Any, str] | None = None
    if baseline['meminfo'].get('MemAvailable_MiB', 0) < MIN_START_MIB:
        preflight_failure = ('initial_MemAvailable', {'minimum_MiB': MIN_START_MIB},
                             'start requires at least 5120 MiB MemAvailable')
    elif baseline['psi']['full']['avg10'] >= PSI_LIMIT:
        preflight_failure = ('initial_memory_psi_full_avg10', {'must_be_below_percent': PSI_LIMIT},
                             'start PSI full avg10 already >=5%')
    elif baseline['gpu']['free_MiB'] < 2600:
        preflight_failure = ('initial_gpu_free_memory', {'minimum_MiB': 2600},
                             f'GPU free memory below 2600 MiB: {baseline["gpu"]["free_MiB"]}')
    elif baseline['meminfo']['MemAvailable_MiB'] - EXPECTED_BYTES / MIB < MIN_ABORT_MIB:
        preflight_failure = ('projected_MemAvailable_after_FP32', {'minimum_MiB': MIN_ABORT_MIB},
                             'projected MemAvailable after FP32 head below 3072 MiB')
    if preflight_failure:
        guard_name, threshold, reason = preflight_failure
        exc = MemoryError(reason)
        run.write_abort(exc, guard_name, threshold,
            {'MemAvailable_MiB': baseline['meminfo'].get('MemAvailable_MiB'),
             'PSI_full_avg10_percent': baseline['psi']['full']['avg10'],
             'GPU_free_MiB': baseline['gpu']['free_MiB']}, None, baseline)
        after_integrity = verify_integrity_baseline()
        after_assets = verify_protected_assets()
        fixtures_after = expected_fixture_manifest()
        fixtures_unchanged = all(fixtures_after[k]['file_sha256'] == fixtures_before[k]['file_sha256'] and
                                 fixtures_after[k]['array_content_sha256'] == fixtures_before[k]['array_content_sha256']
                                 for k in fixtures_before)
        states = run.recover(expected_state_order())
        final = {'integrity_after': after_integrity, 'protected_assets_after': after_assets,
                 'fixtures_after': fixtures_after, 'fixtures_unchanged': fixtures_unchanged,
                 'recovery_sample_count': 0, 'state_recovery': states}
        atomic_write_json(run_dir / 'final_verification.json', final)
        report_result = write_g2_report(run_dir, {'integrity_before': integrity_before}, final, None)
        run.update_manifest(current_run_status=report_result['decision'],
                             final_report=str(ROOT / 'report_exp3g.md'), final_decision=report_result['decision'])
        print(json.dumps({'run_dir': str(run_dir), 'final_decision': report_result['decision'],
                          'report': report_result['report_path']}, ensure_ascii=False))
        return 2
    current: dict[str, Any] | None = None
    sampler = GuardSampler(run, run_dir / 'sampler.jsonl', lambda: current, guarded=True)
    sampler.start()
    lib = None
    handle = None
    source = None
    fp32 = None
    result_code = 2
    hold_observed: float | None = None
    try:
        sampler.check()
        lib = configure_bridge()
        t0 = time.perf_counter()
        handle = lib.bridge_create(str(GGUF).encode(), 512, 64, 4, 16, -1, -1, 1)
        load_s = time.perf_counter() - t0
        if not handle:
            raise RuntimeError('bridge_create returned NULL')
        dims = {'n_embd': int(lib.bridge_n_embd(handle)), 'n_vocab': int(lib.bridge_n_vocab(handle))}
        if dims != {'n_embd': 4096, 'n_vocab': 155648}:
            raise RuntimeError(f'unexpected backbone dimensions: {dims}')
        after_backbone = snapshot('backbone_resident')
        if after_backbone['meminfo']['MemAvailable_MiB'] - EXPECTED_BYTES / MIB < MIN_ABORT_MIB:
            raise MemoryError('projected MemAvailable after FP32 allocation below 3072 MiB with backbone resident')
        if after_backbone['psi']['full']['avg10'] >= PSI_LIMIT:
            raise MemoryError('PSI full avg10 >=5% after backbone load; FP32 allocation withheld')
        sampler.check()
        source = np.load(HEAD, mmap_mode='r', allow_pickle=False)
        if source.shape != EXPECTED_SHAPE or source.dtype != np.float16:
            raise RuntimeError(f'invalid source head shape/dtype: {source.shape}/{source.dtype}')
        if sha256_file(HEAD) != assets_before['lm_head_fp16']['sha256']:
            raise RuntimeError('source FP16 head changed after preflight')
        t0 = time.perf_counter()
        fp32 = np.array(source, dtype=np.float32, order='C', copy=True)
        conversion_ms = (time.perf_counter() - t0) * 1000
        if (fp32.shape != EXPECTED_SHAPE or fp32.dtype != np.float32 or
                not fp32.flags.c_contiguous or fp32.nbytes != EXPECTED_BYTES):
            raise RuntimeError('FP32 head allocation failed shape/dtype/contiguity/size validation')
        run.update_manifest(current_run_status='FP32_HEAD_ALLOCATED',
            backbone={'loaded': True, 'load_seconds': load_s, 'ngl': 16, 'dimensions': dims},
            fp32_allocation={'completed': True, 'shape': list(fp32.shape), 'dtype': str(fp32.dtype),
                'c_contiguous': bool(fp32.flags.c_contiguous), 'nbytes': int(fp32.nbytes),
                'conversion_ms': conversion_ms},
            simultaneous_residency_snapshot=snapshot('backbone_plus_fp32'))
        sampler.check()
        hold_start = time.monotonic()
        while time.monotonic() - hold_start < HOLD_S:
            sampler.check()
            time.sleep(0.05)
        sampler.check()
        hold_observed = time.monotonic() - hold_start
        run.update_manifest(current_run_status='RESIDENCY_HOLD_COMPLETED',
            simultaneous_residency_hold_s=hold_observed)

        for expected in expected_state_order():
            sampler.check()
            fixture_id, pos = expected['fixture_id'], expected['hidden_state_index']
            hidden_path = FIXTURES / f'{fixture_id}_hidden.npy'
            if numpy_file_array_sha256(hidden_path) != FIXTURE_HASHES[fixture_id]:
                raise RuntimeError(f'hidden-state fixture hash mismatch: {fixture_id}')
            hidden_fixture = np.load(hidden_path, mmap_mode='r', allow_pickle=False)
            if hidden_fixture.shape != (4, 4096) or hidden_fixture.dtype != np.float32:
                raise RuntimeError(f'invalid hidden-state fixture: {fixture_id} {hidden_fixture.shape}/{hidden_fixture.dtype}')
            h = np.asarray(hidden_fixture[pos], dtype=np.float32)
            input_hash = numpy_array_sha256(h)
            current = dict(expected)
            started = stamp()
            run.mark_started(expected, started)
            overall_t0 = time.perf_counter()
            fp16_t0 = time.perf_counter()
            ref = np.asarray(source @ h, dtype=np.float32)
            fp16_ms = (time.perf_counter() - fp16_t0) * 1000
            fp32_t0 = time.perf_counter()
            got = np.asarray(fp32 @ h, dtype=np.float32)
            fp32_ms = (time.perf_counter() - fp32_t0) * 1000
            if not np.isfinite(ref).all() or not np.isfinite(got).all():
                raise RuntimeError(f'non-finite logits in {fixture_id} position {pos}')
            exact = bool(np.array_equal(ref, got))
            ref5, got5 = topk(ref, 5), topk(got, 5)
            ref10, got10 = topk(ref, 10), topk(got, 10)
            diff = got.astype(np.float64) - ref.astype(np.float64)
            metrics = {'exact_vector_match': exact,
                'max_abs_error': float(np.max(np.abs(diff))),
                'mean_abs_error': float(np.mean(np.abs(diff))),
                'rms_error': float(np.sqrt(np.mean(diff * diff))),
                'top1_match': ref5[0] == got5[0], 'top5_full_overlap': ref5 == got5,
                'top10_full_overlap': ref10 == got10, 'fp16_top5': ref5, 'fp32_top5': got5,
                'fp16_top10': ref10, 'fp32_top10': got10}
            completed = stamp()
            record = seal_state({'schema_version': SCHEMA_VERSION, 'run_id': run_id,
                'fixture_id': fixture_id, 'hidden_state_index': pos,
                'global_state_index': expected['global_state_index'],
                'input_array_sha256': input_hash, 'source_head_sha256': assets_before['lm_head_fp16']['sha256'],
                'started_at': started, 'completed_at': completed,
                'execution_duration_ms': (time.perf_counter() - overall_t0) * 1000,
                'fp16_duration_ms': fp16_ms, 'fp32_duration_ms': fp32_ms,
                'numerics': metrics, 'status': 'COMPLETED'})
            sampler.check()
            run.commit_state(record)
            current = None
            durable_append_jsonl(run_dir / 'projection_timing.jsonl', {
                'global_state_index': expected['global_state_index'], 'fixture_id': fixture_id,
                'hidden_state_index': pos, 'fp16_duration_ms': fp16_ms, 'fp32_duration_ms': fp32_ms,
                'speedup_fp16_over_fp32': fp16_ms / fp32_ms if fp32_ms else None})
            del hidden_fixture, h, ref, got, diff
        sampler.check()
        run.update_manifest(current_run_status='ALL_STATES_COMMITTED')
        result_code = 0
    except BaseException as exc:
        if not (run_dir / 'abort.json').exists():
            run.write_abort(exc, 'execution_exception', None, {}, current, sampler.latest)
        run.update_manifest(current_run_status='ABORTED', exception=type(exc).__name__ + ': ' + str(exc))
        result_code = 2
    finally:
        # Required ordered teardown: FP32 first, then Q4_K_M backbone.
        fp32 = None
        gc.collect()
        run.update_manifest(fp32_head_released_at=stamp())
        source = None
        gc.collect()
        if handle and lib:
            lib.bridge_free(handle)
            handle = None
        gc.collect()
        run.update_manifest(backbone_released_at=stamp())
        sampler.stop()
        recovery_start = time.monotonic()
        due = recovery_start
        while time.monotonic() - recovery_start < RECOVERY_S:
            now = time.monotonic()
            if now < due:
                time.sleep(due - now)
            durable_append_jsonl(run_dir / 'recovery_timeline.jsonl', snapshot('recovery'))
            due = max(due + SAMPLE_S, time.monotonic() + 0.001)
        recovery_duration_s = time.monotonic() - recovery_start
        recovery_rows = [json.loads(x) for x in (run_dir / 'recovery_timeline.jsonl').read_text().splitlines() if x.strip()]
        after_integrity = verify_integrity_baseline()
        after_assets = verify_protected_assets()
        fixtures_after = expected_fixture_manifest()
        fixtures_unchanged = all(fixtures_after[k]['file_sha256'] == fixtures_before[k]['file_sha256'] and
                                 fixtures_after[k]['array_content_sha256'] == fixtures_before[k]['array_content_sha256']
                                 for k in fixtures_before)
        states = run.recover(expected_state_order())
        final = {'integrity_after': after_integrity, 'protected_assets_after': after_assets,
                 'fixtures_after': fixtures_after, 'fixtures_unchanged': fixtures_unchanged,
                 'recovery_sample_count': len(recovery_rows), 'recovery_duration_s': recovery_duration_s,
                 'state_recovery': states}
        atomic_write_json(run_dir / 'final_verification.json', final)
        report_result = write_g2_report(run_dir,
            {'integrity_before': integrity_before}, final, hold_observed)
        run.update_manifest(current_run_status=report_result['decision'],
                             final_report=str(ROOT / 'report_exp3g.md'),
                             final_decision=report_result['decision'])
        print(json.dumps({'run_dir': str(run_dir), 'last_successful_global_state_index': states['last_successful_global_state_index'],
                          'integrity_ok': after_integrity['all_unchanged'] and fixtures_unchanged,
                          'final_decision': report_result['decision'], 'report': report_result['report_path']}, ensure_ascii=False))
    return result_code


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--offline-tests', action='store_true', help='G1 synthetic fault-injection suite only')
    group.add_argument('--execute-real', action='store_true', help='G2 real CUDA/model validation; requires explicit approval')
    args = parser.parse_args()
    if args.offline_tests:
        report = offline_tests()
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report['all_passed'] else 1
    return run_real()


if __name__ == '__main__':
    raise SystemExit(main())
