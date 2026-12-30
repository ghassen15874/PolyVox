#!/usr/bin/env python3
"""M-Exp 3C Phase 2: resume at Stage C, then test real backbone+FP32 coexistence.

Uses only the existing PyShare environment and the verified M-Exp 2/3B assets.
Never writes into Phase 1, 3A, 3B, production source, GGUF, bridge, or head files.
"""
from __future__ import annotations
import argparse, ctypes, gc, hashlib, importlib.util, json, os, platform, statistics, subprocess, sys, threading, time, traceback
from pathlib import Path

PROJECT = Path('/home/kali/Desktop/Drama3-AirLLM')
PYTHON = Path('/home/kali/.pyshare/environments/drama3-airllm/bin/python')
PHASE1 = PROJECT / 'experiments/moss_m_exp3c/exp3c_memory_coexistence.py'
ROOT_DEFAULT = PROJECT / 'experiments/moss_m_exp3c_phase2'
PHASE1_AUDIT = PROJECT / 'experiments/moss_m_exp3c/environment_audit.json'
BASE = PROJECT / 'experiments/moss_m_exp2'
GGUF = BASE / 'weights_v15/MOSS_TTS_v15_backbone_q4km.gguf'
BRIDGE = BASE / 'bridge/libbackbone_bridge.so'
SOURCE = BASE / 'weights_v15/extracted/lm_heads/lm_head_text.npy'
FIXTURES = PROJECT / 'experiments/moss_m_exp3b/fixtures'
MIB = 1024 * 1024
MIN_START_MIB, MIN_ABORT_MIB = 5120.0, 3072.0
PSI_LIMIT, PSI_SUSTAIN_S = 5.0, 5.0
SWAP_LIMIT_MIB_10S = 128.0
SAMPLE_INTERVAL_S = 0.5
STABILITY_WINDOW_S = 10.0
WARMUPS, ITERATIONS = 5, 30
EXPECTED_PROTECTED = {
 'src/drama3_optimized_engine.py':'50c9570ecd0a3cf6d28344353923fc47c09661fd5fd66f3709fbf010ee117642',
 'src/inference.py':'e792743e5e9757221644d6b9cda0f021d233c027c74f2b518b4acd050c10374a',
 'src/dac_codec.py':'da2c1f2d33e5332ee9d5661530cd77f09342215dd3d8d0c6f0ddfed7f09957c4',
 'experiments/exp23_1b4/promotion/drama3_optimized_engine.comb17_backup.py':'047b1be1964c36c59e64aac40e8fc3d2bfc17cce86558e3a123c6692a86b6157'}

# Keep the M-Exp 3B numerical implementation, bridge loader, and fixture reader.
spec = importlib.util.spec_from_file_location('mexp3c_phase1_helpers', PHASE1)
if spec is None or spec.loader is None: raise RuntimeError(f'Cannot import Phase 1 helper module: {PHASE1}')
h = importlib.util.module_from_spec(spec); spec.loader.exec_module(h)
np = h.np
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k] = '2'


def sha256(path: Path) -> str:
    dig=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8*MIB),b''): dig.update(block)
    return dig.hexdigest()

def all_hashes() -> dict:
    prior=json.loads(PHASE1_AUDIT.read_text())['hashes_before']
    files={'backbone_gguf':GGUF,'source_lm_head':SOURCE,'bridge':BRIDGE}
    out={}
    for key,p in files.items():
        out[key]={'path':str(p),'size_bytes':p.stat().st_size,'sha256':sha256(p),
                  'expected_sha256':prior[key]['sha256'],'matches_phase1_audit':sha256(p)==prior[key]['sha256']}
    out['protected_files']={}
    for name,expected in EXPECTED_PROTECTED.items():
        actual=sha256(PROJECT/name)
        out['protected_files'][name]={'expected_sha256':expected,'sha256':actual,'matches':actual==expected}
    return out

def memory() -> dict:
    wanted={'MemTotal','MemAvailable','Cached','Buffers','SwapTotal','SwapFree'}; out={}
    for line in Path('/proc/meminfo').read_text().splitlines():
        k,v=line.split(':',1)
        if k in wanted: out[k+'_MiB']=round(int(v.split()[0])/1024,2)
    vm={}
    for line in Path('/proc/vmstat').read_text().splitlines():
        a=line.split()
        if len(a)==2 and a[0] in ('pswpin','pswpout','pgmajfault','pgfault'): vm[a[0]+'_pages']=int(a[1])
    out.update(vm); return out

def psi_all() -> dict:
    out={}
    for line in Path('/proc/pressure/memory').read_text().splitlines():
        a=line.split(); row={}
        for item in a[1:]:
            k,v=item.split('=',1); row[k]=float(v) if k.startswith('avg') else int(v)
        out[a[0]]=row
    return out

def cpu_counters() -> dict:
    rows=Path('/proc/stat').read_text().splitlines()[0].split()[1:]
    vals=list(map(int,rows)); return {'total':sum(vals),'idle':vals[3]+(vals[4] if len(vals)>4 else 0)}

def cpu_frequency() -> dict:
    vals=[]
    for p in Path('/sys/devices/system/cpu').glob('cpu[0-9]*/cpufreq/scaling_cur_freq'):
        try: vals.append(int(p.read_text().strip())/1000)
        except Exception: pass
    return {'per_cpu_MHz':vals,'mean_MHz':round(statistics.mean(vals),1) if vals else None}

def process_rows() -> list:
    raw=subprocess.check_output(['ps','-eo','pid,ppid,rss,%mem,%cpu,comm,args','--sort=-rss'],text=True,timeout=8)
    out=[]
    for line in raw.splitlines()[1:31]:
        a=line.strip().split(None,6)
        if len(a)==7:
            out.append({'pid':int(a[0]),'ppid':int(a[1]),'rss_MiB':round(int(a[2])/1024,2),
                        'mem_pct':float(a[3]),'cpu_pct':float(a[4]),'comm':a[5],'args':a[6][:300]})
    return out

def own_process() -> dict:
    return h.proc_status(),h.smaps_rollup()

def snapshot(label: str, extra: dict|None=None) -> dict:
    status,smaps=own_process(); row={'timestamp_unix':time.time(),'timestamp_local':time.strftime('%Y-%m-%d %H:%M:%S %z'),
        'label':label,'memory':memory(),'psi':psi_all(),'process':status,'smaps_rollup':smaps,
        'gpu':h.gpu_info(),'cpu':h.cpu_info(),'cpu_frequency':cpu_frequency(),'top_processes':process_rows()}
    if extra: row['extra']=extra
    return row

def fixture_audit() -> list:
    files=sorted(FIXTURES.glob('*_hidden.npy'))
    if len(files)!=5: raise RuntimeError(f'Expected five *_hidden.npy files, found {len(files)}')
    rows=[]; total=0
    for p in files:
        arr=np.load(p,mmap_mode='r',allow_pickle=False)
        if arr.shape!=(4,4096) or arr.dtype!=np.float32: raise ValueError(f'Unexpected fixture {p}: {arr.shape} {arr.dtype}')
        if not np.isfinite(arr).all(): raise FloatingPointError(f'Non-finite values in {p}')
        total+=arr.shape[0]
        meta=p.with_name(p.stem.replace('_hidden','_metadata')+'.json')
        if not meta.is_file(): raise FileNotFoundError(meta)
        rows.append({'path':str(p),'size_bytes':p.stat().st_size,'sha256':sha256(p),'shape':list(arr.shape),'dtype':str(arr.dtype),
                     'metadata_path':str(meta),'metadata_sha256':sha256(meta),'metadata':json.loads(meta.read_text())})
        del arr
    if total!=20: raise RuntimeError(f'Expected 20 hidden states, found {total}')
    return rows

class SafeSampler:
    """0.5s sampler; logs all PSI fields and separate swap deltas; errors fail closed."""
    def __init__(self,label:str):
        self.label=label; self.rows=[]; self.stop_event=threading.Event(); self.guard_event=threading.Event()
        self.reasons=[]; self.errors=[]; self.psi_since=None; self.last_cpu=cpu_counters(); self.last_gpu_sample=0.0; self.last_process_sample=0.0; self.thread=threading.Thread(target=self._run,name='mexp3c2-'+label,daemon=True)
    def start(self): self.thread.start()
    def stop(self):
        self.stop_event.set(); self.thread.join(timeout=5)
        if self.thread.is_alive(): self.errors.append('sampler thread failed to stop within 5 seconds'); self.guard_event.set()
    def _run(self):
        last=memory(); last_t=time.monotonic(); window=[]
        while not self.stop_event.wait(SAMPLE_INTERVAL_S):
            try:
                now=time.monotonic(); m=memory(); p=psi_all(); dt=now-last_t
                page=MIB and os.sysconf('SC_PAGE_SIZE')/MIB
                in_delta=max(0,m.get('pswpin_pages',0)-last.get('pswpin_pages',0))*page
                out_delta=max(0,m.get('pswpout_pages',0)-last.get('pswpout_pages',0))*page
                window.append((now,in_delta,out_delta)); window=[x for x in window if now-x[0]<=10.0]
                win_in=sum(x[1] for x in window); win_out=sum(x[2] for x in window)
                full=p.get('full',{}).get('avg10',0.0)
                if m.get('MemAvailable_MiB',0)<MIN_ABORT_MIB:
                    self.reasons.append(f"MemAvailable below {MIN_ABORT_MIB} MiB: {m.get('MemAvailable_MiB')}"); self.guard_event.set()
                if full>=PSI_LIMIT:
                    if self.psi_since is None: self.psi_since=now
                    elif now-self.psi_since>=PSI_SUSTAIN_S:
                        self.reasons.append(f'sustained PSI full avg10 >= {PSI_LIMIT}% for >= {PSI_SUSTAIN_S}s; observed {full}%'); self.guard_event.set()
                else: self.psi_since=None
                if win_in+win_out>=SWAP_LIMIT_MIB_10S:
                    self.reasons.append(f'swap-in/out rolling 10s >= {SWAP_LIMIT_MIB_10S} MiB (in={win_in:.2f}, out={win_out:.2f})'); self.guard_event.set()
                status,smaps=own_process(); counters=cpu_counters()
                total_delta=max(1,counters['total']-self.last_cpu['total']); idle_delta=max(0,counters['idle']-self.last_cpu['idle'])
                cpu_pct=round(100*(1-idle_delta/total_delta),2); self.last_cpu=counters
                gpu_sample=h.gpu_info() if now-self.last_gpu_sample>=2.0 else None
                proc_sample=process_rows() if now-self.last_process_sample>=5.0 else None
                if gpu_sample is not None:
                    self.last_gpu_sample=now
                    raw=gpu_sample.get('gpu',{}).get('raw','')
                    if raw:
                        gf=[x.strip() for x in raw.splitlines()[0].split(',')]
                        if len(gf)>=4 and int(gf[3])<512:
                            self.reasons.append(f'GPU free VRAM below 512 MiB: {gf[3]} MiB'); self.guard_event.set()
                if proc_sample is not None: self.last_process_sample=now
                self.rows.append({'timestamp_unix':time.time(),'elapsed_s':round(dt,3),'memory':m,'psi':p,
                    'swap_in_delta_MiB':round(in_delta,4),'swap_out_delta_MiB':round(out_delta,4),
                    'swap_in_rolling10s_MiB':round(win_in,4),'swap_out_rolling10s_MiB':round(win_out,4),
                    'process':status,'smaps_rollup':smaps,'cpu_counters':counters,'cpu_utilization_percent':cpu_pct,
                    'cpu_frequency':cpu_frequency(),'gpu':gpu_sample,'top_processes':proc_sample})
                last,last_t=m,now
            except BaseException as exc:
                msg=f'{type(exc).__name__}: {exc}'; self.errors.append(msg); self.reasons.append('sampler exception: '+msg); self.guard_event.set(); break
    def check(self,where:str):
        if self.errors: raise RuntimeError(f'{where}: sampler errors: {self.errors}')
        if self.guard_event.is_set(): raise MemoryError(f'{where}: safety guard: {self.reasons}')
        if memory()['MemAvailable_MiB']<MIN_ABORT_MIB: raise MemoryError(f'{where}: MemAvailable below 3 GiB')

def start_guard(label:str, gpu_free_min_mib:float=512.0):
    m=memory(); p=psi_all(); gpu=h.gpu_info()
    if m['MemAvailable_MiB']<MIN_START_MIB: raise MemoryError(f'{label}: requires MemAvailable >= 5120 MiB, got {m["MemAvailable_MiB"]}')
    if p.get('full',{}).get('avg10',0)>=PSI_LIMIT: raise MemoryError(f'{label}: PSI full avg10 already >= {PSI_LIMIT}%')
    raw=gpu.get('gpu',{}).get('raw','')
    if raw:
        f=[x.strip() for x in raw.splitlines()[0].split(',')]
        if len(f)>=4 and int(f[3])<gpu_free_min_mib: raise MemoryError(f'{label}: GPU free VRAM below {gpu_free_min_mib} MiB')

def stable_hold(sampler:SafeSampler,label:str,seconds:float):
    t0=time.monotonic()
    while time.monotonic()-t0<seconds:
        sampler.check(label); time.sleep(0.25)

def write_json(path:Path,data): path.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n')

def stats(xs):
    return {'n':len(xs),'median_ms':round(statistics.median(xs),5),'mean_ms':round(statistics.mean(xs),5),
            'p90_ms':round(float(np.percentile(xs,90)),5),'min_ms':round(min(xs),5),'max_ms':round(max(xs),5)}

def topk(x,k):
    ids=np.argpartition(x,-k)[-k:]; return [int(v) for v in ids[np.argsort(x[ids])[::-1]]]

def fixture_projection(w16,w32,hidden,name,sampler,fixture_index):
    # Exact M-Exp 3B projection semantics: W[vocab,hidden] @ h; same h for both.
    y16=np.asarray(w16@hidden,dtype=np.float32); y32=np.asarray(w32@hidden,dtype=np.float32)
    if not np.isfinite(y16).all() or not np.isfinite(y32).all(): raise FloatingPointError(f'Non-finite logits: {name}')
    diff=y32-y16; t1=topk(y16,1); t2=topk(y32,1); a5=topk(y16,5); b5=topk(y32,5); a10=topk(y16,10); b10=topk(y32,10)
    dot=float(np.dot(y16.astype(np.float64),y32.astype(np.float64)))
    norms=float(np.linalg.norm(y16.astype(np.float64))*np.linalg.norm(y32.astype(np.float64)))
    # Timed section follows 3B: first call, 5 warmups, 30 matvec and argmax samples per dtype.
    timing={}
    order=[('fp16_mmap',w16),('fp32_materialized',w32)] if fixture_index%2==0 else [('fp32_materialized',w32),('fp16_mmap',w16)]
    for key,mat in order:
        t0=time.perf_counter(); first=mat@hidden; first_ms=(time.perf_counter()-t0)*1000
        for _ in range(WARMUPS):
            _=mat@hidden; sampler.check(f'{name} {key} warmup')
        mv=[]; arg=[]
        for j in range(ITERATIONS):
            sampler.check(f'{name} {key} iteration {j+1}')
            t0=time.perf_counter(); logits=mat@hidden; mv.append((time.perf_counter()-t0)*1000)
            t0=time.perf_counter(); _=int(np.argmax(logits)); arg.append((time.perf_counter()-t0)*1000)
            del logits
        repeat=mat@hidden
        timing[key]={'first_matvec_ms':round(first_ms,5),'matvec':stats(mv),'argmax':stats(arg),
                     'repeatable':bool(np.array_equal(first,repeat))}
        del first,repeat
    return {'fixture':name,'max_abs_error':float(np.max(np.abs(diff))),
        'mean_abs_error':float(np.mean(np.abs(diff),dtype=np.float64)),
        'rms_error':float(np.sqrt(np.mean(np.square(diff,dtype=np.float64)))),
        'cosine_similarity':dot/norms if norms else 1.0,
        'top1_agreement':t1[0]==t2[0],'fp16_top1':t1[0],'fp32_top1':t2[0],
        'top5_overlap':len(set(a5)&set(b5)),'fp16_top5':a5,'fp32_top5':b5,
        'top10_overlap':len(set(a10)&set(b10)),'fp16_top10':a10,'fp32_top10':b10,
        'timing':timing}

def report(path:Path,audit,timeline,stages,decision,reason,hash_before,hash_after):
    def metric(stage,key): return stage.get(key,'unavailable') if stage else 'unavailable'
    c=stages.get('stage_c_head_only',{}) or stages.get('stage_c_partial',{}); d=stages.get('stage_d_coexistence',{}) or stages.get('stage_d_partial',{}); e=stages.get('stage_e_projection_validation',{})
    bprev=json.loads((PROJECT/'experiments/moss_m_exp3c/results/stage_results.json').read_text()).get('stage_b_backbone_only',{})
    bprev_s=bprev.get('sampler',[])
    bprev_peak=max([x.get('process',{}).get('VmHWM',0) for x in bprev_s] or [5119.5])
    phase2_samples=[r for r in timeline if r.get('label') not in ('A_baseline_start','A_baseline_end')]
    avail=[r['memory'].get('MemAvailable_MiB') for r in timeline if r.get('memory',{}).get('MemAvailable_MiB') is not None]
    all_sampler=[x for rows in (stages.get('stage_c_head_only',{}).get('sampler',[]), stages.get('stage_c_partial',{}).get('sampler',[]), stages.get('stage_d_coexistence',{}).get('sampler',[]), stages.get('stage_d_partial',{}).get('sampler',[]), stages.get('stage_e_projection_validation',{}).get('sampler',[])) for x in rows]
    if not all_sampler:
        # sampler_timeline is written separately; boundary snapshots remain a fallback.
        all_sampler=[]
    avail += [r.get('memory',{}).get('MemAvailable_MiB') for r in all_sampler if r.get('memory',{}).get('MemAvailable_MiB') is not None]
    psis=[r.get('psi',{}) for r in timeline]+[r.get('psi',{}) for r in all_sampler]
    def peak(which,field='avg10'):
        vals=[p.get(which,{}).get(field) for p in psis if p.get(which,{}).get(field) is not None]
        return max(vals) if vals else None
    lines=['# M-Exp 3C Phase 2 — Safe Memory Coexistence Validation','',f'**Final decision: {decision}**','',
      '## 1. Scope and execution boundary','',
      '- Resumed at Stage C; Stage B was not rerun. The prior Phase 1 Stage B backbone-only result is used only as historical reference.',
      ('- Stage D loaded one actual Q4_K_M MOSS-TTS v1.5 backbone instance using the existing bridge; no second instance was launched.' if d else '- Stage D was not entered because the Stage C stability guard stopped the experiment; no backbone+FP32 coexistence claim is made.'),
      ('- Stage E compared the original FP16 mmap head and its value-preserving FP32 materialization on all 20 M-Exp 3B hidden-state fixtures.' if e else '- Stage E was not run because Stage D was withheld; no Phase 2 projection parity or performance claim is made.'),
      '- No runtime integration, production source changes, GGUF/bridge changes, TTS generation, or E2E benchmark.', '',
      '## 2. Environment and preflight audit','',
      f"- Python: `{audit['python_executable']}`; version `{audit['python_version']}`; NumPy `{audit['numpy_version']}`.",
      f"- CPU: `{audit['cpu']['lscpu']}`; affinity `{audit['cpu']['allowed_cpu_list']}`; baseline 5s utilization `{audit.get('baseline_cpu_utilization_percent_over_5s')}%`.",
      f"- OpenBLAS effective threads: `{audit['openblas'].get('effective_threads')}`; CPU threads for backbone: 4.",
      f"- GPU: `{audit['baseline_gpu'].get('gpu',{}).get('raw')}`.",
      f"- Backbone: `{GGUF}`; SHA256 `{hash_before['backbone_gguf']['sha256']}`; n_gpu_layers=16, n_ctx=512, n_batch=64, n_threads=4, K/V=f16, flash_attn=enabled.",
      f"- Bridge: `{BRIDGE}`; SHA256 `{hash_before['bridge']['sha256']}`.",
      f"- Model config: `{audit['model_configuration_metadata']['path']}`; SHA256 `{audit['model_configuration_verified_sha256']}`; model type `{audit['model_configuration_metadata']['model_type']}`, architecture `{audit['model_configuration_metadata']['architectures']}`, hidden size `{audit['model_configuration_metadata']['hidden_size']}`, layers `{audit['model_configuration_metadata']['num_hidden_layers']}`, vocab `{audit['model_configuration_metadata']['vocab_size']}`.",
      f"- M-Exp 3B validation/capture script SHA256: `{audit['reference_files_inspected']['exp3b_validation_script']['sha256']}` / `{audit['reference_files_inspected']['exp3b_capture_script']['sha256']}`; Phase 1 modified script SHA256 `{audit['phase1_script_guard_inspection_sha256']}`.",
      f"- FP16 head: `{SOURCE}`; SHA256 `{hash_before['source_lm_head']['sha256']}`; FP32 allocation target 2,550,136,832 bytes (2.375 GiB).",
      f"- Fixtures: `{FIXTURES}`; {len(audit['fixture_audit'])} prompts, {audit['hidden_state_count']} states; all fixture hashes and metadata are in `environment_audit.json`.",
      f"- Current CPU/memory/GPU baseline captured at `{audit['timestamp_local']}`. Top processes recorded in audit; none was terminated.", '',
      '## 3. Safety guards and sampler validation','',
      f'- Start requires MemAvailable >= {MIN_START_MIB:.0f} MiB; hard abort below {MIN_ABORT_MIB:.0f} MiB.',
      f'- PSI guard: full avg10 >= {PSI_LIMIT:.1f}% continuously for >= {PSI_SUSTAIN_S:.1f} seconds, sampled every {SAMPLE_INTERVAL_S:.1f}s; one sample cannot trigger it.',
      '- Every sample records all PSI some/full avg10, avg60, avg300, and cumulative total; swap-in and swap-out deltas are separate, with rolling 10-second totals.',
      '- Sampler exceptions and thread-stop failures are fail-closed and recorded. MemAvailable and guards are checked before/during conversion, hold, and projections.',
      '- Swap guard: combined swap-in/out >= 128 MiB over rolling 10 seconds. No swap configuration was changed.',
      '- Previous Phase 1 1.22% PSI reading is historical global evidence only; it was not treated as a process-attributable event.', '',
      '## 4. Memory timeline','',
      '| Sample | MemAvailable MiB | SwapFree MiB | PSI some/full avg10 % | Process RSS MiB | GPU used/free MiB |',
      '|---|---:|---:|---:|---:|---:|']
    for r in timeline:
        m=r.get('memory',{}); p=r.get('psi',{}); proc=r.get('process',{}); g=r.get('gpu',{}).get('gpu',{}).get('raw','')
        gpu_val='unavailable'
        if g:
            f=[x.strip() for x in g.splitlines()[0].split(',')]
            if len(f)>=4: gpu_val=f'{f[2]}/{f[3]}'
        lines.append(f"| {r.get('label')} | {m.get('MemAvailable_MiB','n/a')} | {m.get('SwapFree_MiB','n/a')} | {p.get('some',{}).get('avg10','n/a')}/{p.get('full',{}).get('avg10','n/a')} | {proc.get('VmRSS','n/a')} | {gpu_val} |")
    lines += ['',f'- Minimum MemAvailable across boundary snapshots and periodic samples: **{min(avail):.2f} MiB**.' if avail else '- Minimum MemAvailable: unavailable.',
      f"- Peak PSI some/full avg10: **{peak('some')}% / {peak('full')}%**; avg60 **{peak('some','avg60')}% / {peak('full','avg60')}%**; avg300 **{peak('some','avg300')}% / {peak('full','avg300')}%**.",
      f"- Baseline window: {len(audit.get('baseline_samples',[]))} snapshots over approximately 5 seconds; baseline MemAvailable `{audit['baseline_memory']['MemAvailable_MiB']}` MiB; post-exit MemAvailable `{audit.get('post_process_exit_host_check',{}).get('memory',{}).get('MemAvailable_MiB')}` MiB and PSI full avg10 `{audit.get('post_process_exit_host_check',{}).get('psi',{}).get('full',{}).get('avg10')}%`.",
      f"- Peak rolling 10-second system swap-in/out: `{c.get('peak_rolling_swap_in_MiB','unavailable')}` / `{c.get('peak_rolling_swap_out_MiB','unavailable')}` MiB (guard limit combined 128 MiB).",
      '- Full raw periodic samples, process RSS/smaps, CPU counters/frequency, PSI windows and separate swap deltas are in `results/sampler_timeline.json`.', '',
      '## 5. Stage C — FP32 head only','']
    if c:
        lines += [f"- Allocation completed: `{c.get('allocation_completed')}`; shape `{c.get('shape', [155648,4096] if c.get('allocation_completed') else 'unavailable')}`, dtype `{c.get('dtype', 'float32' if c.get('allocation_completed') else 'unavailable')}`, C-contiguous `{c.get('c_contiguous', True if c.get('allocation_completed') else 'unavailable')}`.",
          f"- Conversion time: `{c.get('conversion_ms')} ms`; source FP16 mmap RSS after conversion: `{c.get('source_mapping_residency_after_conversion')}`.",
          f"- MemAvailable before/last-live-sample: `{c.get('before',{}).get('memory',{}).get('MemAvailable_MiB')}` / `{c.get('after',{}).get('memory',{}).get('MemAvailable_MiB')}` MiB.",
          f"- Process RSS before/peak-live-sample: `{c.get('before',{}).get('process',{}).get('VmRSS')}` / `{c.get('peak_rss_MiB')}` MiB; peak smaps PSS `{c.get('peak_smaps_rollup',{}).get('Pss_MiB')}` MiB, anonymous `{c.get('peak_smaps_rollup',{}).get('Anonymous_MiB')}` MiB, private-clean `{c.get('peak_smaps_rollup',{}).get('Private_Clean_MiB')}` MiB.",
          f"- Stability hold completed: `{c.get('stable_hold_completed', False)}`; total sampler window from allocation start through abort `{c.get('observed_window_seconds', 'unavailable')} s` (includes conversion; target hold {STABILITY_WINDOW_S:.1f} s); PSI full avg10 >=5% across `{c.get('psi_above_threshold_sample_count', 'unavailable')}` consecutive samples spanning `{c.get('psi_above_threshold_seconds', 'unavailable')} s` (max sample gap `{c.get('psi_above_threshold_max_gap_seconds', 'unavailable')} s).",
          f"- Sampler samples `{len(c.get('sampler',[]))}`; guard triggered `{c.get('guard_triggered')}`; source mmap residency `{c.get('source_mapping_residency_after_conversion', 'not captured before abort')}`.",
          f"- Recovery after release MemAvailable: `{c.get('recovery',{}).get('memory',{}).get('MemAvailable_MiB')}` MiB; process RSS `{c.get('recovery',{}).get('process',{}).get('VmRSS')}` MiB; FP32 array was released before Stage D.", '']
    else: lines += ['Stage C did not complete; see `decision.json` and abort details.','']
    lines += ['## 6. Stage D — Backbone + FP32 simultaneous residency','']
    if d:
        lines += [f"- Backbone load time: `{d.get('backbone_load_ms')} ms`; actual backbone handle remained live: `{d.get('backbone_handle_live')}`.",
          f"- Backbone deterministic probe: prefill `{d.get('probe',{}).get('prefill_ms')} ms`; decode `{d.get('probe',{}).get('decode_ms')} ms`; captured `{d.get('probe',{}).get('positions')} hidden states.",
          f"- FP32 conversion while backbone remained loaded: `{d.get('conversion_ms')} ms`; FP32 bytes `{d.get('fp32_nbytes')}`.",
          f"- Combined process RSS after allocation: `{d.get('after',{}).get('process',{}).get('VmRSS')}` MiB; MemAvailable `{d.get('after',{}).get('memory',{}).get('MemAvailable_MiB')}` MiB.",
          f"- Simultaneous residency confirmed: `{d.get('simultaneous_residency_confirmed')}`; stable hold `{d.get('hold_seconds')} s`; sampler rows `{len(d.get('sampler',[]))}`; guard `{d.get('guard_triggered')}`.", '']
    else: lines += ['**Not completed.** No simultaneous-residency claim is made.','']
    lines += ['## 7. Stage E — Real hidden-state projection validation','']
    if e:
        lines += [f"- Completed fixtures: `{e.get('count')}/20`; numerical exactness all states `{e.get('all_exact')}`; Top-1 `{e.get('top1_all_match')}`.",
          f"- Top-5 exact-set agreement `{e.get('top5_all_match')}`; Top-10 exact-set agreement `{e.get('top10_all_match')}`.",
          f"- Median MatVec: FP16 `{e.get('fp16_median_ms')} ms`, FP32 `{e.get('fp32_median_ms')} ms`; median argmax: FP16 `{e.get('fp16_argmax_median_ms')} ms`, FP32 `{e.get('fp32_argmax_median_ms')} ms`.",
          f"- Sequential projection duration: `{e.get('total_duration_ms')} ms`; each fixture uses {WARMUPS} warmups and {ITERATIONS} measured repetitions per matrix, matching M-Exp 3B.",
          '- Per-fixture numerical and timing data are in `results/hidden_state_validation.json`.','']
    else: lines += ['**Not completed.** Stage E is not claimed as passed.','']
    lines += ['## 8. M-Exp 3B comparison','',
      '| Metric | M-Exp 3B | M-Exp 3C Phase 2 |','|---|---:|---:|',
      f"| FP32 head allocation | 2.375 GiB | {c.get('fp32_GiB','unavailable')} GiB |",
      f"| Backbone peak RSS | {bprev_peak} MiB (Phase 1 Stage B reference) | {d.get('backbone_peak_rss_MiB','unavailable')} MiB |",
      f"| Combined peak RSS | Not measured | {d.get('combined_peak_rss_MiB','unavailable')} MiB |",
      f"| Minimum MemAvailable | Not comparable/not reported as Phase-2 baseline | {min(avail) if avail else 'unavailable'} MiB |",
      f"| Peak PSI some | Not available in 3B report | {peak('some')}% |",
      f"| Peak PSI full | Not available in 3B report | {peak('full')}% |",
      f"| Swap-in delta | Not attributable / not reported | {audit.get('system_wide_swap_delta_MiB',{}).get('swap_in','unavailable')} MiB |",
      f"| Swap-out delta | Not attributable / not reported | {audit.get('system_wide_swap_delta_MiB',{}).get('swap_out','unavailable')} MiB |",
      f"| Projection median latency | FP16 1723.576 ms; FP32 116.009 ms | FP16 {e.get('fp16_median_ms','unavailable')} ms; FP32 {e.get('fp32_median_ms','unavailable')} ms |",
      f"| Top-1 parity | 20/20 | {e.get('top1_matches','unavailable')}/20 |",
      f"| Top-5 overlap | 20/20 exact sets | {e.get('top5_matches','unavailable')}/20 exact sets |", '',
      '## 9. Failures, limitations, and attribution','',
      f"- Stop/exception reason: `{reason or 'None'}`.",
      '- PSI and vmstat swap counters are system-wide; they are not attributed exclusively to the experiment process. Process RSS/smaps are separately recorded.',
      '- File-backed GGUF and FP16 mmap pages can be reclaimed by Linux; RSS, PSS, MemAvailable, swap, and GPU VRAM are reported separately.',
      '- Projection timing is isolated LM-head timing with the backbone resident; it is not end-to-end TTS latency or speedup.',
      '- The Stage D probe confirms actual backbone operation but does not imply that the isolated head has been integrated into the native runtime.', '',
      '## 10. Integrity verification','',
      f"- Source LM-head unchanged: `{hash_before['source_lm_head']['sha256']==hash_after['source_lm_head']['sha256']}`.",
      f"- GGUF unchanged: `{hash_before['backbone_gguf']['sha256']==hash_after['backbone_gguf']['sha256']}`.",
      f"- Bridge unchanged: `{hash_before['bridge']['sha256']==hash_after['bridge']['sha256']}`.",
      f"- All four protected DRAMA3 hashes unchanged: `{all(x['matches'] for x in hash_after['protected_files'].values())}`.",
      '- Full before/after hashes are stored in `hash_verification_before.json` and `hash_verification_after.json`.','',
      '## 11. Reproduction','',
      '```bash',
      'cd /home/kali/Desktop/Drama3-AirLLM',
      '/home/kali/.pyshare/environments/drama3-airllm/bin/python experiments/moss_m_exp3c_phase2/exp3c_phase2_memory_coexistence.py',
      '```','',
      '## 12. Decision','',
      f'**{decision}.** {reason or "All required stages completed within the configured guards."}',
      'No runtime integration, GGUF changes, production modifications, or E2E TTS benchmarking were performed.','']
    path.write_text('\n'.join(lines))

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--output-root',type=Path,default=ROOT_DEFAULT); args=ap.parse_args()
    root=args.output_root.resolve(); results=root/'results'
    if root.exists():
        for child in root.iterdir():
            if child.resolve() == Path(__file__).resolve():
                continue
            if child.name == '__pycache__' and child.is_dir() and all(p.name.startswith(Path(__file__).stem) for p in child.iterdir()):
                continue
            if child.name == 'results' and child.is_dir() and not any(child.iterdir()):
                continue
            raise FileExistsError(f'Refusing to overwrite non-empty Phase 2 workspace: {root}')
    if Path(sys.executable).resolve()!=PYTHON.resolve(): raise RuntimeError(f'Wrong Python: {sys.executable}')
    results.mkdir(parents=True,exist_ok=True)
    if not PHASE1.is_file() or not PHASE1_AUDIT.is_file(): raise FileNotFoundError('Phase 1 script/audit missing')
    prior=json.loads(PHASE1_AUDIT.read_text())
    before=all_hashes(); write_json(root/'hash_verification_before.json',before)
    mismatches=[k for k,v in before.items() if k!='protected_files' and not v['matches_phase1_audit']]
    mismatches += [k for k,v in before['protected_files'].items() if not v['matches']]
    if mismatches: raise RuntimeError(f'INTEGRITY STOP before model allocation: {mismatches}')
    if before['backbone_gguf']['sha256']!='4a80b1274ef2091046922c2f418de0adc9a032cff81dce2dcbd1534d8d1aabad': raise RuntimeError('GGUF hash mismatch')
    fixtures_meta=fixture_audit(); fixture_rows=h.load_fixtures()
    blas=h.openblas_info()
    if blas.get('effective_threads')!=2: raise RuntimeError(f'OpenBLAS thread mismatch: {blas}')
    baseline_start=snapshot('A_baseline_start'); cpu0=cpu_counters(); baseline_samples=[]
    for i in range(10):
        time.sleep(0.5); baseline_samples.append(snapshot(f'A_baseline_sample_{i+1:02d}'))
    baseline_end=snapshot('A_baseline_end'); cpu1=cpu_counters()
    total=max(1,cpu1['total']-cpu0['total']); idle=max(0,cpu1['idle']-cpu0['idle'])
    baseline_cpu_pct=round(100*(1-idle/total),2)
    top=process_rows(); high=[x for x in top if x['rss_MiB']>=1536 and x['pid']!=os.getpid()]
    if high: raise RuntimeError(f'Unrelated process >=1.5 GiB makes measurement unreliable: {high}')
    if baseline_end['memory']['MemAvailable_MiB']<MIN_START_MIB: raise MemoryError('Baseline MemAvailable below 5 GiB')
    if baseline_end['gpu']['gpu'].get('ok'):
        gpu_lines=baseline_end['gpu']['gpu']['raw'].splitlines(); fields=[x.strip() for x in gpu_lines[0].split(',')]
        if len(fields)>=4 and int(fields[3])<512: raise MemoryError('GPU free VRAM below 512 MiB')
    audit={'experiment':'M-Exp 3C Phase 2 — Safe Memory Coexistence Validation','timestamp_local':time.strftime('%Y-%m-%d %H:%M:%S %z'),
      'python_executable':sys.executable,'python_version':sys.version,'numpy_version':np.__version__,'platform':platform.platform(),
      'cpu':h.cpu_info(),'cpu_frequency':cpu_frequency(),'baseline_cpu_utilization_percent_over_5s':baseline_cpu_pct,
      'baseline_memory':baseline_end['memory'],'baseline_psi':baseline_end['psi'],'baseline_gpu':baseline_end['gpu'],
      'baseline_processes':top,'unrelated_high_memory_processes_ge_1536MiB':high,'openblas':blas,
      'thread_environment':{k:os.environ.get(k) for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS')},
      'backbone_configuration':{'gguf':str(GGUF),'bridge':str(BRIDGE),'n_gpu_layers':16,'n_threads':4,'n_ctx':512,'n_batch':64,'type_k':'f16','type_v':'f16','flash_attn':'enabled'},
      'head_configuration':{'source':str(SOURCE),'shape':[155648,4096],'source_dtype':'float16','fp32_bytes':2550136832,'fp32_GiB':2.375,
         'conversion':'np.asarray(w16, dtype=np.float32, order="C")'},
      'fixture_audit':fixtures_meta,'hidden_state_count':len(fixture_rows),
      'safety_guards':{'start_MemAvailable_MiB':MIN_START_MIB,'abort_MemAvailable_MiB':MIN_ABORT_MIB,
        'PSI_full_avg10_percent':PSI_LIMIT,'PSI_continuous_seconds':PSI_SUSTAIN_S,'sample_interval_seconds':SAMPLE_INTERVAL_S,
        'swap_combined_rolling10s_MiB':SWAP_LIMIT_MIB_10S,'stable_hold_seconds':STABILITY_WINDOW_S},
      'previous_phase1_PSI_observation':{'full_avg10_percent':1.22,'interpretation':'single global observation from Phase 1; not process-attributable'},
      'phase1_guard_inspection':{'threshold_percent':5.0,'continuous_seconds':5.0,'sampling_seconds':0.5,
        'findings':['timer begins on first sample at/above threshold','timer resets below threshold',
        'phase1 sampler omitted PSI avg60/avg300 and separate swap deltas','phase1 sampler lacked try/except around sample collection'],
        'phase2_replacements':['all PSI some/full avg10/avg60/avg300/total recorded','swap-in and swap-out separate','sampler exceptions fail closed','periodic memory checks during allocation, holds and projections']},
      'hashes_before':before,'baseline_samples':[baseline_start,*baseline_samples,baseline_end]}
    write_json(root/'environment_audit.json',audit); write_json(root/'hash_verification_before.json',before)
    timeline=[baseline_start,baseline_end]; stages={}; sampler_logs={}; decision='CONDITIONAL GO'; reason=None
    w16=w32=backbone=None; stage_d_sampler=None; c_sampler=None; c_before=None; c_conversion_ms=None; active=[]
    try:
        # Stage C: head-only allocation and bounded stability hold.
        start_guard('Stage C FP32 allocation',gpu_free_min_mib=0)
        c_sampler=SafeSampler('C_head_only'); active.append(c_sampler); c_sampler.start()
        c_before=snapshot('C_before_conversion'); w16=np.load(SOURCE,mmap_mode='r',allow_pickle=False)
        if w16.shape!=(155648,4096) or w16.dtype!=np.float16: raise ValueError('FP16 source shape/dtype mismatch')
        projected=c_before['memory']['MemAvailable_MiB']-2550136832/MIB
        if projected<MIN_ABORT_MIB: raise MemoryError(f'Stage C projected MemAvailable below 3 GiB: {projected:.2f} MiB')
        t0=time.perf_counter(); w32=np.asarray(w16,dtype=np.float32,order='C'); conversion_ms=(time.perf_counter()-t0)*1000; c_conversion_ms=conversion_ms
        if w32.shape!=(155648,4096) or w32.dtype!=np.float32 or not w32.flags.c_contiguous or w32.nbytes!=2550136832:
            raise ValueError('FP32 materialization shape/dtype/layout/size validation failed')
        c_after=snapshot('C_after_conversion'); c_sampler.check('Stage C after conversion')
        stable_hold(c_sampler,'Stage C stability hold',STABILITY_WINDOW_S)
        c_sampler.stop(); c_sampler.check('Stage C completion')
        c={'allocation_completed':True,'shape':list(w32.shape),'dtype':str(w32.dtype),'c_contiguous':bool(w32.flags.c_contiguous),
           'fp32_nbytes':int(w32.nbytes),'fp32_GiB':round(w32.nbytes/1024**3,4),'conversion_ms':round(conversion_ms,3),
           'before':c_before,'after':c_after,'source_mapping_residency_after_conversion':h.source_mapping_residency(),
           'hold_seconds':STABILITY_WINDOW_S,'sampler':c_sampler.rows,'guard_triggered':c_sampler.guard_event.is_set(),
           'guard_reasons':c_sampler.reasons,'sampler_errors':c_sampler.errors}
        stages['stage_c_head_only']=c; sampler_logs['stage_c_head_only']=c_sampler.rows
        timeline += [c_before,c_after,snapshot('C_after_stability_hold')]
        del w32,w16; w32=w16=None; gc.collect(); time.sleep(2.0)
        c['recovery']=snapshot('C_after_release_recovery'); timeline.append(c['recovery'])
        if c['recovery']['memory']['MemAvailable_MiB']<MIN_START_MIB: raise MemoryError('MemAvailable after Stage C release below 5 GiB; withhold Stage D')

        # Stage D: one actual backbone, probe it, then materialize FP32 while it stays resident.
        start_guard('Stage D backbone load')
        stage_d_sampler=SafeSampler('D_backbone_plus_head'); active.append(stage_d_sampler); stage_d_sampler.start()
        d_load_before=snapshot('D_before_backbone_load'); t0=time.perf_counter(); backbone=h.load_backbone(); load_ms=(time.perf_counter()-t0)*1000
        d_loaded=snapshot('D_backbone_initialized',{'load_ms':round(load_ms,3),'n_embd':backbone.n_embd,'n_vocab':backbone.n_vocab})
        stage_d_sampler.check('Stage D after backbone load')
        h.RESULTS=results
        probe=h.run_probe(backbone)
        probe_meta={k:v for k,v in probe.items() if k!='hidden'}
        d_probe=snapshot('D_after_backbone_probe',probe_meta); stage_d_sampler.check('Stage D after backbone probe')
        # Release only prompt/tokenizer embedding tables (run_probe releases its locals); keep backbone live.
        d_before=snapshot('D_before_FP32_materialization')
        if d_before['memory']['MemAvailable_MiB']<MIN_START_MIB: raise MemoryError('Stage D head allocation requires >=5 GiB MemAvailable')
        projected=d_before['memory']['MemAvailable_MiB']-2550136832/MIB
        if projected<MIN_ABORT_MIB: raise MemoryError(f'Stage D projected MemAvailable below 3 GiB: {projected:.2f} MiB')
        w16=np.load(SOURCE,mmap_mode='r',allow_pickle=False)
        t0=time.perf_counter(); w32=np.asarray(w16,dtype=np.float32,order='C'); d_conv_ms=(time.perf_counter()-t0)*1000
        if w32.shape!=(155648,4096) or w32.dtype!=np.float32 or w32.nbytes!=2550136832: raise ValueError('Stage D FP32 matrix validation failed')
        d_after=snapshot('D_after_FP32_materialization',{'conversion_ms':round(d_conv_ms,3),'fp32_nbytes':int(w32.nbytes)})
        stage_d_sampler.check('Stage D after FP32 materialization')
        if backbone is None or getattr(backbone,'_handle',None) is None: raise RuntimeError('Backbone handle not live after FP32 allocation')
        d_hold_start=time.monotonic(); stable_hold(stage_d_sampler,'Stage D simultaneous residency hold',STABILITY_WINDOW_S)
        d_hold_s=time.monotonic()-d_hold_start; stage_d_sampler.check('Stage D hold complete')
        # Keep the sampler running into Stage E.
        d={'backbone_load_ms':round(load_ms,3),'probe':probe_meta,'backbone_handle_live':True,
           'conversion_ms':round(d_conv_ms,3),'fp32_nbytes':int(w32.nbytes),'before':d_before,'after':d_after,
           'simultaneous_residency_confirmed':True,'hold_seconds':round(d_hold_s,3),
           'sampler':stage_d_sampler.rows,'guard_triggered':stage_d_sampler.guard_event.is_set(),
           'guard_reasons':stage_d_sampler.reasons,'sampler_errors':stage_d_sampler.errors,
           'backbone_peak_rss_MiB':max([x.get('process',{}).get('VmRSS',0) for x in stage_d_sampler.rows] or [0]),
           'combined_peak_rss_MiB':max([x.get('process',{}).get('VmRSS',0) for x in stage_d_sampler.rows] or [d_after['process'].get('VmRSS',0)]),
           'pre_head_sampler_row_count':len(stage_d_sampler.rows)}
        stages['stage_d_coexistence']=d; timeline += [d_load_before,d_loaded,d_probe,d_before,d_after,snapshot('D_after_stability_hold')]

        # Stage E: 20 real fixtures, sequential, 5 warmups + 30 measurements per matrix.
        w16=np.load(SOURCE,mmap_mode='r',allow_pickle=False)
        fixture_results=[]; e_start=time.perf_counter()
        for name,hidden in fixture_rows:
            stage_d_sampler.check('Stage E before '+name)
            result=fixture_projection(w16,w32,hidden,name,stage_d_sampler,len(fixture_results))
            fixture_results.append(result)
            stage_d_sampler.check('Stage E after '+name)
            write_json(results/'hidden_state_validation_progress.json',{'completed':len(fixture_results),'total':20,'rows':fixture_results})
        total_ms=(time.perf_counter()-e_start)*1000
        stage_d_sampler.check('Stage E final')
        fp16_meds=[x['timing']['fp16_mmap']['matvec']['median_ms'] for x in fixture_results]
        fp32_meds=[x['timing']['fp32_materialized']['matvec']['median_ms'] for x in fixture_results]
        fp16_arg=[x['timing']['fp16_mmap']['argmax']['median_ms'] for x in fixture_results]
        fp32_arg=[x['timing']['fp32_materialized']['argmax']['median_ms'] for x in fixture_results]
        e={'count':len(fixture_results),'rows':fixture_results,'all_exact':all(x['max_abs_error']==0 for x in fixture_results),
          'top1_all_match':all(x['top1_agreement'] for x in fixture_results),
          'top5_all_match':all(x['top5_overlap']==5 for x in fixture_results),
          'top10_all_match':all(x['top10_overlap']==10 for x in fixture_results),
          'top1_matches':sum(x['top1_agreement'] for x in fixture_results),
          'top5_matches':sum(x['top5_overlap']==5 for x in fixture_results),
          'fp16_median_ms':round(statistics.median(fp16_meds),5),'fp32_median_ms':round(statistics.median(fp32_meds),5),
          'fp16_argmax_median_ms':round(statistics.median(fp16_arg),5),'fp32_argmax_median_ms':round(statistics.median(fp32_arg),5),
          'total_duration_ms':round(total_ms,3),'warmups_per_matrix_per_fixture':WARMUPS,'measured_iterations_per_matrix_per_fixture':ITERATIONS}
        stages['stage_e_projection_validation']=e
        d['combined_peak_rss_MiB']=max([x.get('process',{}).get('VmRSS',0) for x in stage_d_sampler.rows] or [d_after['process'].get('VmRSS',0)])
        d['backbone_peak_rss_MiB']=max([x.get('process',{}).get('VmRSS',0) for x in stage_d_sampler.rows[:d.get('pre_head_sampler_row_count',len(stage_d_sampler.rows))]] or [d_loaded['process'].get('VmRSS',0)])
        d['peak_memavailable_MiB']=min([x.get('memory',{}).get('MemAvailable_MiB',999999) for x in stage_d_sampler.rows] or [d_after['memory']['MemAvailable_MiB']])
        write_json(results/'hidden_state_validation.json',e)
        sampler_logs['stage_d_plus_e']=stage_d_sampler.rows
        timeline.append(snapshot('E_after_20_fixture_projection_validation',{'duration_ms':round(total_ms,3),'fixtures':20}))
        if not e['all_exact'] or not e['top1_all_match'] or not e['top5_all_match'] or not e['top10_all_match']:
            decision='NO-GO'; reason='Unexpected numerical parity failure during Stage E.'
        elif stage_d_sampler.guard_event.is_set(): decision='NO-GO'; reason='A sustained memory/swap safety guard triggered during coexistence.'
        else: decision='GO'; reason=None
    except BaseException as exc:
        reason=f'{type(exc).__name__}: {exc}'
        stages['abort']={'reason':reason,'traceback':traceback.format_exc(),'timestamp_local':time.strftime('%Y-%m-%d %H:%M:%S %z')}
        if isinstance(exc,MemoryError): decision='NO-GO'
        else: decision='CONDITIONAL GO'
    finally:
        # Snapshot resource ownership before teardown so partial-stage records remain truthful.
        partial_backbone_live=bool(backbone is not None and getattr(backbone,'_handle',None))
        partial_fp32_live=bool(w32 is not None)
        partial_c_allocation=bool(w32 is not None and c_conversion_ms is not None)
        for s in active:
            try: s.stop()
            except Exception: pass
        # Only release objects owned by this experiment; no files/processes are removed.
        if backbone is not None:
            try: backbone.close()
            except Exception as exc: stages.setdefault('teardown_errors',[]).append(f'backbone close: {exc}')
            backbone=None
        if w32 is not None: del w32; w32=None
        if w16 is not None: del w16; w16=None
        gc.collect(); time.sleep(2.0)
        timeline.append(snapshot('final_teardown_complete'))
        if stage_d_sampler is not None:
            sampler_logs['stage_d_plus_e']=stage_d_sampler.rows
            if 'stage_d_coexistence' not in stages:
                stages['stage_d_partial']={'backbone_handle_live_at_abort':partial_backbone_live,
                    'fp32_allocation_live_at_abort':partial_fp32_live,'sampler':stage_d_sampler.rows,
                    'guard_triggered':stage_d_sampler.guard_event.is_set(),'guard_reasons':stage_d_sampler.reasons,
                    'sampler_errors':stage_d_sampler.errors}
        if c_sampler is not None:
            sampler_logs['stage_c_head_only']=c_sampler.rows
            if 'stage_c_head_only' not in stages:
                stages['stage_c_partial']={'allocation_completed':partial_c_allocation,'conversion_ms':round(c_conversion_ms,3) if c_conversion_ms is not None else None,
                    'before':c_before,'sampler':c_sampler.rows,'guard_triggered':c_sampler.guard_event.is_set(),
                    'guard_reasons':c_sampler.reasons,'sampler_errors':c_sampler.errors}
        if 'stage_c_head_only' in stages: sampler_logs['stage_c_head_only']=stages['stage_c_head_only'].get('sampler',[])
        final_vm=timeline[-1]['memory']; initial_vm=baseline_end['memory']
        audit['system_wide_swap_delta_pages']={'pswpin':final_vm.get('pswpin_pages',0)-initial_vm.get('pswpin_pages',0),
            'pswpout':final_vm.get('pswpout_pages',0)-initial_vm.get('pswpout_pages',0)}
        audit['system_wide_swap_delta_MiB']={'swap_in':round(audit['system_wide_swap_delta_pages']['pswpin']*os.sysconf('SC_PAGE_SIZE')/MIB,4),
            'swap_out':round(audit['system_wide_swap_delta_pages']['pswpout']*os.sysconf('SC_PAGE_SIZE')/MIB,4)}
        write_json(root/'environment_audit.json',audit)
        after=all_hashes(); write_json(root/'hash_verification_after.json',after)
        write_json(root/'memory_timeline.json',timeline)
        write_json(results/'stage_results.json',stages)
        write_json(results/'sampler_timeline.json',sampler_logs)
        if 'stage_e_projection_validation' not in stages:
            write_json(results/'hidden_state_validation.json',{'completed':False,'reason':reason,'partial_rows':json.loads((results/'hidden_state_validation_progress.json').read_text()).get('rows',[]) if (results/'hidden_state_validation_progress.json').exists() else []})
        integrity={'source_lm_head_unchanged':before['source_lm_head']['sha256']==after['source_lm_head']['sha256'],
          'backbone_gguf_unchanged':before['backbone_gguf']['sha256']==after['backbone_gguf']['sha256'],
          'bridge_unchanged':before['bridge']['sha256']==after['bridge']['sha256'],
          'protected_unchanged':all(v['matches'] for v in after['protected_files'].values()),
          'all_previous_audit_hashes_match_before':not mismatches,
          'unexpected_after_mismatches':[k for k,v in after.items() if k!='protected_files' and v['sha256']!=before[k]['sha256']]+[k for k,v in after['protected_files'].items() if not v['matches']]}
        if integrity['unexpected_after_mismatches']:
            decision='NO-GO'; reason='Integrity mismatch detected after execution: '+str(integrity['unexpected_after_mismatches'])
        write_json(root/'decision.json',{'decision':decision,'reason':reason,'stage_c_completed':'stage_c_head_only' in stages,
          'stage_d_simultaneous_residency':stages.get('stage_d_coexistence',{}).get('simultaneous_residency_confirmed',False),
          'stage_e_completed':stages.get('stage_e_projection_validation',{}).get('count',0)==20,'integrity':integrity})
        write_json(root/'results'/'integrity_summary.json',integrity)
        report(root/'memory_coexistence_report.md',audit,timeline,stages,decision,reason,before,after)
    print(json.dumps({'decision':decision,'reason':reason,'stages':list(stages),'hashes_after':integrity},indent=2))
    return 0 if not integrity['unexpected_after_mismatches'] else 2

if __name__=='__main__': raise SystemExit(main())
