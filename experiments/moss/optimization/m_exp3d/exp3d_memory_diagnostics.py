#!/home/kali/.pyshare/environments/drama3-airllm/bin/python
"""M-Exp3D: desktop baseline, FP32 text-head-only allocation, and recovery."""
import gc, hashlib, json, os, platform, statistics, subprocess, sys, threading, time, traceback
from collections import deque
from pathlib import Path
from datetime import datetime, timezone

PROJECT=Path("/home/kali/Desktop/Drama3-AirLLM"); ROOT=PROJECT/"experiments/moss_m_exp3d"
PYTHON=Path("/home/kali/.pyshare/environments/drama3-airllm/bin/python")
SOURCE=PROJECT/"experiments/moss_m_exp2/weights_v15/extracted/lm_heads/lm_head_text.npy"
MIB=1024*1024; INTERVAL=.5; BASELINE_S=120; RECOVERY_S=120; MAX_HOLD_S=30
PSI_LIMIT=5.; PSI_SUSTAIN_S=5.; MIN_START_MIB=5120.; MIN_ABORT_MIB=3072.; SWAP_LIMIT_MIB_10S=128.
EXPECTED={
"source_lm_head":"8aa716de6349980b0a550933afe5539ad24c1e17767760757aec0f7e702b4166",
"src/drama3_optimized_engine.py":"50c9570ecd0a3cf6d28344353923fc47c09661fd5fd66f3709fbf010ee117642",
"src/inference.py":"e792743e5e9757221644d6b9cda0f021d233c027c74f2b518b4acd050c10374a",
"src/dac_codec.py":"da2c1f2d33e5332ee9d5661530cd77f09342215dd3d8d0c6f0ddfed7f09957c4",
"backup_engine":"047b1be1964c36c59e64aac40e8fc3d2bfc17cce86558e3a123c6692a86b6157",
"backbone_gguf":"4a80b1274ef2091046922c2f418de0adc9a032cff81dce2dcbd1534d8d1aabad",
"backbone_bridge":"ef5daae495b109a4000b40784665b15bc7a0a65c379f6244ee01799a173407b2"}
FILES={"source_lm_head":SOURCE,"src/drama3_optimized_engine.py":PROJECT/"src/drama3_optimized_engine.py",
"src/inference.py":PROJECT/"src/inference.py","src/dac_codec.py":PROJECT/"src/dac_codec.py",
"backup_engine":PROJECT/"experiments/exp23_1b4/promotion/drama3_optimized_engine.comb17_backup.py",
"backbone_gguf":PROJECT/"experiments/moss_m_exp2/weights_v15/MOSS_TTS_v15_backbone_q4km.gguf",
"backbone_bridge":PROJECT/"experiments/moss_m_exp2/bridge/libbackbone_bridge.so"}
def nowstamp():
 return {"unix":time.time(),"utc":datetime.now(timezone.utc).isoformat(),"local":datetime.now().astimezone().isoformat()}
def digest(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(8*MIB),b""): h.update(b)
 return h.hexdigest()
def meminfo():
 d={}
 for line in Path("/proc/meminfo").read_text().splitlines():
  k,v=line.split(":",1); a=v.split()
  if a and a[0].isdigit(): d[k+"_MiB"]=round(int(a[0])/1024,4) if len(a)>1 and a[1]=="kB" else int(a[0])
 return d
VM_KEYS={"pswpin","pswpout","pgfault","pgmajfault","pgscan_kswapd","pgscan_direct","pgsteal_kswapd","pgsteal_direct","allocstall","compact_stall","workingset_refault","workingset_activate"}
def vmstat():
 d={}
 for l in Path("/proc/vmstat").read_text().splitlines():
  a=l.split()
  if len(a)==2 and a[0] in VM_KEYS:d[a[0]]=int(a[1])
 return d
def psi():
 d={}
 for l in Path("/proc/pressure/memory").read_text().splitlines():
  a=l.split(); r={}
  for x in a[1:]:
   k,v=x.split("=",1); r[k]=float(v) if k.startswith("avg") else int(v)
  if a[0] in ("some","full"):d[a[0]]=r
 if any(k not in d or any(x not in d[k] for x in ("avg10","avg60","avg300","total")) for k in ("some","full")):raise RuntimeError("invalid PSI")
 return d
def cpu_count():
 a=Path("/proc/stat").read_text().splitlines()[0].split()[1:];v=list(map(int,a))
 return {"total":sum(v),"idle":v[3]+(v[4] if len(v)>4 else 0)}
def selfmem():
 st={}
 for l in Path("/proc/self/status").read_text().splitlines():
  if l.startswith(("VmRSS:","VmHWM:","VmSize:","Threads:")):
   k,v=l.split(":",1);st[k]=v.strip()
 a=Path("/proc/self/stat").read_text().split();st["minor_faults"]=int(a[9]);st["major_faults"]=int(a[11])
 sm={}
 for l in Path("/proc/self/smaps_rollup").read_text().splitlines():
  if l.startswith(("Rss:","Pss:","Pss_Anon:","Pss_File:","Private_Clean:","Private_Dirty:","Anonymous:","Swap:")):
   k,v=l.split(":",1);sm[k]=round(int(v.split()[0])/1024,3)
 return {"status":st,"smaps_rollup_MiB":sm}
def processes(n=15):
 raw=subprocess.check_output(["ps","-eo","pid,ppid,rss,%mem,%cpu,comm,args","--sort=-rss"],text=True,timeout=8);out=[]
 for l in raw.splitlines()[1:n+1]:
  a=l.strip().split(None,6)
  if len(a)!=7:continue
  pid=int(a[0]);r={"pid":pid,"ppid":int(a[1]),"rss_MiB":round(int(a[2])/1024,2),"mem_pct":float(a[3]),"cpu_pct":float(a[4]),"comm":a[5],"args":a[6][:220],"pss_MiB":None}
  try:
   for s in Path(f"/proc/{pid}/smaps_rollup").read_text().splitlines():
    if s.startswith("Pss:"):r["pss_MiB"]=round(int(s.split()[1])/1024,2);break
  except (OSError,ValueError):pass
  out.append(r)
 return out
def gpu():
 try:
  p=subprocess.run(["nvidia-smi","--query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu","--format=csv,noheader,nounits"],capture_output=True,text=True,timeout=5)
  return {"returncode":p.returncode,"raw":p.stdout.strip(),"error":p.stderr.strip()[:200]}
 except Exception as e:return {"error":repr(e)}
def snapshot(phase,label):
 m=meminfo();c=cpu_count();t=m.get("MemTotal_MiB",0);a=m.get("MemAvailable_MiB",0)
 return {"phase":phase,"label":label,"time":nowstamp(),"meminfo":m,"vmstat":vmstat(),"psi":psi(),"cpu":{"counters":c,"memory_utilization_percent":round(100*(t-a)/t,3) if t else None},"self_process":selfmem(),"top_processes":processes(),"gpu":gpu()}
def jwrite(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
def append(p,x):
 with p.open("a") as f:f.write(json.dumps(x,ensure_ascii=False,allow_nan=False)+"\n");f.flush()
def readlines(p):return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
class Sampler:
 def __init__(self,name,path,guard=False):
  self.name=name;self.path=path;self.guard=guard;self.stop_event=threading.Event();self.trigger=threading.Event()
  self.errors=[];self.reasons=[];self.psi_since=None;self.rows=0;self.last_cpu=cpu_count();self.last_vm=vmstat()
  self.last_proc=0.;self.window=deque();self.t0=time.monotonic();self.thread=threading.Thread(target=self.run,daemon=True,name="mexp3d-"+name)
 def start(self):self.thread.start()
 def fail(self,msg):self.errors.append(msg);self.reasons.append("monitoring failure: "+msg);self.trigger.set()
 def stop(self):
  self.stop_event.set();self.thread.join(5)
  if self.thread.is_alive():self.fail("sampler thread failed to stop in 5 seconds")
 def run(self):
  due=time.monotonic()
  try:
   while not self.stop_event.is_set():
    if self.stop_event.wait(max(0,due-time.monotonic())):break
    t=time.monotonic();m=meminfo();v=vmstat();p=psi()
    required=("MemAvailable_MiB","MemFree_MiB","Cached_MiB","Buffers_MiB","SwapTotal_MiB","SwapFree_MiB")
    if any(k not in m or not isinstance(m[k],(int,float)) for k in required):raise RuntimeError("invalid meminfo")
    if any(not isinstance(v.get(k),int) for k in ("pswpin","pswpout","pgfault","pgmajfault")):raise RuntimeError("invalid vmstat")
    page=os.sysconf("SC_PAGE_SIZE")/MIB
    di=max(0,v["pswpin"]-self.last_vm["pswpin"])*page;do=max(0,v["pswpout"]-self.last_vm["pswpout"])*page
    self.window.append((t,di,do))
    while self.window and t-self.window[0][0]>10:self.window.popleft()
    wi=sum(x[1] for x in self.window);wo=sum(x[2] for x in self.window);full=p["full"]["avg10"]
    if self.guard:
     if m["MemAvailable_MiB"]<MIN_ABORT_MIB:self.reasons.append(f"MemAvailable below abort threshold: {m['MemAvailable_MiB']} MiB");self.trigger.set()
     if full>=PSI_LIMIT:
      if self.psi_since is None:self.psi_since=t
      elif t-self.psi_since>=PSI_SUSTAIN_S:self.reasons.append(f"PSI full avg10 >=5% continuously {t-self.psi_since:.3f}s; sample={full}%");self.trigger.set()
     else:self.psi_since=None
     if wi+wo>=SWAP_LIMIT_MIB_10S:self.reasons.append(f"rolling 10s swap-in+out {wi+wo:.3f} MiB >= {SWAP_LIMIT_MIB_10S} MiB");self.trigger.set()
    c=cpu_count();dt=max(1,c["total"]-self.last_cpu["total"]);idle=max(0,c["idle"]-self.last_cpu["idle"]);self.last_cpu=c
    top=None
    if t-self.last_proc>=5:top=processes();self.last_proc=t
    total=m["MemTotal_MiB"]
    row={"phase":self.name,"time":nowstamp(),"elapsed_s":round(t-self.t0,3),"meminfo":m,"vmstat":v,"psi":p,
     "swap_delta_since_previous_sample_MiB":{"in":round(di,4),"out":round(do,4)},
     "swap_rolling_10s_MiB":{"in":round(wi,4),"out":round(wo,4)},
     "cpu":{"utilization_percent":round(100*(1-idle/dt),3),"memory_utilization_percent":round(100*(total-m["MemAvailable_MiB"])/total,3)},
     "self_process":selfmem(),"top_processes":top}
    append(self.path,row);self.rows+=1;self.last_vm=v;due=max(due+INTERVAL,t+.001)
  except BaseException as e:self.fail(type(e).__name__+": "+str(e))
 def check(self):
  if self.errors:raise RuntimeError(str(self.errors))
  if self.trigger.is_set():raise MemoryError(str(self.reasons))
def deltas(a,b):
 page=os.sysconf("SC_PAGE_SIZE")/MIB;d={}
 for k in VM_KEYS:
  if k in a and k in b:d[k+"_delta"]=b[k]-a[k]
 d["swap_in_MiB"]=round((b["pswpin"]-a["pswpin"])*page,4);d["swap_out_MiB"]=round((b["pswpout"]-a["pswpout"])*page,4)
 return d
def pct(v,p):
 import numpy as np
 return round(float(np.percentile(v,p)),4) if v else None
def summarize(rows):
 def get(fn):return [float(x) for r in rows if (x:=fn(r)) is not None]
 def st(v):return {"n":len(v),"median":round(statistics.median(v),4) if v else None,"p90":pct(v,90),"min":round(min(v),4) if v else None,"max":round(max(v),4) if v else None}
 av=get(lambda r:r["meminfo"].get("MemAvailable_MiB"));so=get(lambda r:r["psi"]["some"].get("avg10"));fu=get(lambda r:r["psi"]["full"].get("avg10"))
 above={}
 for th in (1,3,5):
  sec=0.
  for i,r in enumerate(rows[:-1]):
   if r["psi"]["full"]["avg10"]>th:sec+=max(0,min(1.,rows[i+1]["time"]["unix"]-r["time"]["unix"]))
  above[str(th)+"_percent_seconds_est"]=round(sec,3)
 return {"sample_count":len(rows),"duration_s":round(rows[-1]["time"]["unix"]-rows[0]["time"]["unix"],3) if len(rows)>1 else 0,
 "MemAvailable_MiB":st(av),"PSI_some_avg10_percent":st(so),"PSI_full_avg10_percent":st(fu),
 "time_above_PSI_full_avg10":above}
def proc_diff(a,b):
 aa={x["pid"]:x for x in (a or [])};bb={x["pid"]:x for x in (b or [])};out=[]
 for pid in set(aa)|set(bb):
  x=aa.get(pid);y=bb.get(pid)
  if x and y:out.append({"pid":pid,"comm":y["comm"],"rss_delta_MiB":round(y["rss_MiB"]-x["rss_MiB"],2),"pss_delta_MiB":round(y["pss_MiB"]-x["pss_MiB"],2) if x.get("pss_MiB") is not None and y.get("pss_MiB") is not None else None})
  elif y:out.append({"pid":pid,"comm":y["comm"],"status":"appeared","rss_after_MiB":y["rss_MiB"],"pss_after_MiB":y.get("pss_MiB")})
  else:out.append({"pid":pid,"comm":x["comm"],"status":"disappeared","rss_before_MiB":x["rss_MiB"],"pss_before_MiB":x.get("pss_MiB")})
 return sorted(out,key=lambda x:abs(x.get("pss_delta_MiB") or x.get("rss_delta_MiB") or 0),reverse=True)
def main():
 if Path(sys.executable).resolve()!=PYTHON.resolve():raise RuntimeError("wrong interpreter "+sys.executable)
 if any((ROOT/n).exists() for n in ("phase_a_baseline.jsonl","phase_b_fp32_allocation.jsonl","phase_c_recovery.jsonl","results.json")):
  raise RuntimeError("M-Exp3D output already exists; refusing to overwrite prior measurements")
 import numpy as np
 before={}
 for k,p in FILES.items():
  if not p.is_file():raise FileNotFoundError(p)
  h=digest(p);before[k]={"path":str(p),"size_bytes":p.stat().st_size,"sha256":h,"expected_sha256":EXPECTED[k],"matches_expected":h==EXPECTED[k]}
 if not all(x["matches_expected"] for x in before.values()):raise RuntimeError("preflight SHA256 mismatch; no experiment run")
 src=np.load(SOURCE,mmap_mode="r",allow_pickle=False)
 if src.shape!=(155648,4096) or src.dtype!=np.float16:raise RuntimeError(f"bad source {src.shape} {src.dtype}")
 source_meta={"shape":list(src.shape),"dtype":str(src.dtype),"nbytes":int(src.nbytes),"sha256":before["source_lm_head"]["sha256"]};del src
 env={"timestamp":nowstamp(),"python_executable":sys.executable,"python_version":sys.version,"numpy_version":np.__version__,
 "platform":platform.platform(),"kernel":platform.release(),"cpu_model":next((x.split(":",1)[1].strip() for x in Path("/proc/cpuinfo").read_text().splitlines() if x.startswith("model name")),"unknown"),
 "logical_cpus":os.cpu_count(),"cpu_affinity":sorted(os.sched_getaffinity(0)),"gpu":gpu(),"source_matrix":source_meta,
 "expected_fp32_bytes":2550136832,"expected_fp32_MiB":round(2550136832/MIB,3),
 "safety":{"sample_interval_s":INTERVAL,"psi_full_avg10_limit_percent":PSI_LIMIT,"psi_sustained_s":PSI_SUSTAIN_S,
 "minimum_start_MemAvailable_MiB":MIN_START_MIB,"minimum_abort_MemAvailable_MiB":MIN_ABORT_MIB,
 "rolling_10s_swap_in_plus_out_limit_MiB":SWAP_LIMIT_MIB_10S,"max_allocation_hold_s":MAX_HOLD_S},
 "initial_meminfo":meminfo(),"initial_psi":psi(),"initial_vmstat":vmstat()}
 freqs=[]
 for p in Path("/sys/devices/system/cpu").glob("cpu[0-9]*/cpufreq/scaling_cur_freq"):
  try:freqs.append(int(p.read_text())/1000)
  except Exception:pass
 env["cpu_frequency_MHz"]={"per_cpu":freqs,"mean":round(statistics.mean(freqs),1) if freqs else None}
 jwrite(ROOT/"environment_audit.json",env);jwrite(ROOT/"hash_verification_before.json",before)
 # A: baseline 120s, 0.5s samples.
 bp=ROOT/"phase_a_baseline.jsonl";bs=Sampler("baseline",bp);bs.start();time.sleep(BASELINE_S);bs.stop()
 if bs.errors:raise RuntimeError("baseline sampler failed "+str(bs.errors))
 br=readlines(bp)
 if len(br)<220:raise RuntimeError(f"baseline insufficient: {len(br)} samples")
 # B: fail closed on inherited start protections.
 pre=snapshot("phase_b","before_allocation");allocation={"attempted":False,"completed":False,"triggered":False,"trigger_time":None,"reasons":[]}
 last=br[-20:];page=os.sysconf("SC_PAGE_SIZE")/MIB
 base_swap10=((last[-1]["vmstat"]["pswpin"]-last[0]["vmstat"]["pswpin"])+(last[-1]["vmstat"]["pswpout"]-last[0]["vmstat"]["pswpout"]))*page
 start_ok=pre["meminfo"]["MemAvailable_MiB"]>=MIN_START_MIB and pre["psi"]["full"]["avg10"]<PSI_LIMIT and base_swap10<SWAP_LIMIT_MIB_10S
 if pre["meminfo"]["MemAvailable_MiB"]<MIN_START_MIB:allocation["reasons"].append("MemAvailable below inherited 5 GiB start threshold")
 if pre["psi"]["full"]["avg10"]>=PSI_LIMIT:allocation["reasons"].append("PSI full avg10 already >=5% before allocation")
 if base_swap10>=SWAP_LIMIT_MIB_10S:allocation["reasons"].append(f"baseline rolling swap-in+out {base_swap10:.3f} MiB >=128 MiB")
 alloc_path=ROOT/"phase_b_fp32_allocation.jsonl";alloc_start=None;alloc_end=None;sam=None;fp32=None
 if start_ok:
  allocation["attempted"]=True;alloc_start=snapshot("phase_b","allocation_start");sam=Sampler("fp32_allocation",alloc_path,True);sam.start()
  try:
   t0=time.perf_counter();src=np.load(SOURCE,mmap_mode="r",allow_pickle=False);fp32=np.array(src,dtype=np.float32,order="C",copy=True);conversion=(time.perf_counter()-t0)*1000;del src
   if fp32.shape!=(155648,4096) or fp32.dtype!=np.float32 or not fp32.flags.c_contiguous or fp32.nbytes!=2550136832:raise RuntimeError("FP32 allocation validation failed")
   allocation.update({"completed":True,"conversion_ms":round(conversion,3),"shape":list(fp32.shape),"dtype":str(fp32.dtype),"c_contiguous":bool(fp32.flags.c_contiguous),"nbytes":int(fp32.nbytes),"allocated_event":nowstamp(),"process_after_conversion":selfmem()})
   hold=time.monotonic()
   while time.monotonic()-hold<MAX_HOLD_S:
    try:sam.check()
    except (MemoryError,RuntimeError) as e:allocation["triggered"]=True;allocation["trigger_time"]=nowstamp();allocation["reasons"]+=sam.reasons or [str(e)];break
    time.sleep(.05)
   if sam.trigger.is_set() and not allocation["triggered"]:allocation["triggered"]=True;allocation["trigger_time"]=nowstamp();allocation["reasons"]+=sam.reasons
   if not allocation["triggered"]:allocation["hold_completed_s"]=round(time.monotonic()-hold,3)
  except BaseException as e:
   allocation["error"]=type(e).__name__+": "+str(e)
   if sam.trigger.is_set():allocation["triggered"]=True;allocation["trigger_time"]=nowstamp();allocation["reasons"]+=sam.reasons
  finally:
   allocation["process_before_release"]=selfmem();allocation["release_event"]=nowstamp();fp32=None;gc.collect()
   allocation["released"]=True;allocation["process_after_release"]=selfmem();sam.stop()
   allocation["sampler_errors"]=sam.errors;allocation["sampler_trigger_reasons"]=sam.reasons;allocation["sample_count"]=sam.rows
   alloc_end=snapshot("phase_b","after_release")
 else:allocation["skipped_reason"]="Start protections not satisfied; fail-closed, FP32 not allocated"
 jwrite(ROOT/"allocation_release_events.json",{"allocation":allocation,"baseline_swap_last10s_MiB":round(base_swap10,4),
 "baseline_start":br[0],"baseline_end":br[-1],"pre_allocation_snapshot":pre,"post_release_snapshot":alloc_end})
 # C: recovery, minimum 120s.
 rp=ROOT/"phase_c_recovery.jsonl";rs=Sampler("recovery",rp);rs.start();time.sleep(RECOVERY_S);rs.stop()
 if rs.errors:raise RuntimeError("recovery sampler failed "+str(rs.errors))
 rr=readlines(rp)
 if len(rr)<220:raise RuntimeError(f"recovery insufficient: {len(rr)} samples")
 after={}
 for k,p in FILES.items():
  h=digest(p);after[k]={"path":str(p),"size_bytes":p.stat().st_size,"sha256":h,"expected_sha256":EXPECTED[k],"matches_expected":h==EXPECTED[k],"unchanged_from_before":h==before[k]["sha256"]}
 jwrite(ROOT/"hash_verification_after.json",after)
 phases={"baseline":summarize(br),"fp32_allocation":summarize(readlines(alloc_path)) if alloc_path.exists() else None,"recovery":summarize(rr)}
 bd=deltas(br[0]["vmstat"],br[-1]["vmstat"]);rd=deltas(rr[0]["vmstat"],rr[-1]["vmstat"]);ad=deltas(alloc_start["vmstat"],alloc_end["vmstat"]) if alloc_start and alloc_end else None
 pbase=br[-1]["top_processes"];palloc=(alloc_end or {}).get("top_processes",[]);prec=rr[-1].get("top_processes") or []
 proc={"baseline_to_allocation_end":proc_diff(pbase,palloc),"baseline_to_recovery_end":proc_diff(pbase,prec)}
 b=phases["baseline"]["PSI_full_avg10_percent"];a=phases["fp32_allocation"]["PSI_full_avg10_percent"] if phases["fp32_allocation"] else None
 baseline_pressure=bool((b["median"] is not None and b["median"]>=1) or (b["max"] is not None and b["max"]>=5) or phases["baseline"]["time_above_PSI_full_avg10"]["1_percent_seconds_est"]>=10)
 increase=bool(a and b["median"] is not None and a["median"] is not None and ((a["median"]-b["median"]>=1) or (a["max"] is not None and b["max"] is not None and a["max"]-b["max"]>=3)))
 if not allocation["attempted"]:decision="BASELINE_PRESSURE" if baseline_pressure else "INCONCLUSIVE"
 elif allocation["triggered"]:decision="MIXED_PRESSURE" if baseline_pressure and increase else ("FP32_ASSOCIATED_PRESSURE" if increase else "INCONCLUSIVE")
 elif baseline_pressure and increase:decision="MIXED_PRESSURE"
 elif increase:decision="FP32_ASSOCIATED_PRESSURE"
 elif baseline_pressure:decision="BASELINE_PRESSURE"
 else:decision="NO_SIGNIFICANT_PRESSURE"
 bav=phases["baseline"]["MemAvailable_MiB"];rav=phases["recovery"]["MemAvailable_MiB"];rpsi=phases["recovery"]["PSI_full_avg10_percent"]
 recovered=bool(abs(rav["median"]-bav["median"])<=max(512.,.05*bav["median"]) and abs(rpsi["median"]-b["median"])<=max(.5,.5*max(b["median"],.1)))
 integrity=all(x["unchanged_from_before"] for x in after.values())
 results={"experiment":"M-Exp3D","decision":decision,"scope":{"backbone_loaded":False,"runtime_modified":False,"prior_results_modified":False,"normal_apps_stopped":False,"fp32_head_only":True},
 "allocation":allocation,"phase_summaries":phases,"system_wide_counter_deltas":{"baseline":bd,"fp32_allocation_period":ad,"recovery":rd},
 "process_memory_deltas":proc,"baseline_pressure_detected":baseline_pressure,"material_FP32_associated_increase_detected":increase,"recovered_to_baseline_ranges":recovered,
 "interpretation_rule":"Baseline pressure: median full PSI avg10 >=1%, or max >=5%, or estimated >1% duration >=10s. Material increase: allocation median exceeds baseline by >=1 percentage point, or allocation max exceeds baseline max by >=3 points. Descriptive classification, not proof of exclusive causation.",
 "integrity":{"before":before,"after":after,"all_unchanged":integrity},"durations_s":{"baseline":phases["baseline"]["duration_s"],"allocation":phases["fp32_allocation"]["duration_s"] if phases["fp32_allocation"] else None,"recovery":phases["recovery"]["duration_s"]},"source_matrix":source_meta}
 jwrite(ROOT/"results.json",results)
 lines=["# M-Exp3D — PSI Attribution & Memory Pressure Diagnosis","",f"**Final decision: {decision}**","","## Scope and safety","",
 "- Desktop baseline was observed without allocating the FP32 matrix; normal applications/services remained running.",
 "- Phase B, if entered, materialized only the extracted text LM-head as an independent C-contiguous FP32 array. No backbone was loaded.",
 "- No production files, earlier experiment results, weights, GGUF, bridge, swap settings, or unrelated processes were modified.",
 f"- Interpreter: {sys.executable}; Python {platform.python_version()}; NumPy {np.__version__}.",
 f"- FP16 source: {SOURCE}; shape {source_meta['shape']}; expected FP32 allocation 2,550,136,832 bytes (2.375 GiB).",
 f"- Guards: PSI full avg10 >=5% continuously for 5s; MemAvailable abort below {MIN_ABORT_MIB} MiB; allocation start >= {MIN_START_MIB} MiB; swap-in+out rolling 10s >= {SWAP_LIMIT_MIB_10S} MiB; maximum hold {MAX_HOLD_S}s.",
 "","## Phase outcomes","",f"- Baseline: {phases['baseline']['duration_s']}s, {phases['baseline']['sample_count']} samples.",
 f"- FP32 allocation attempted={allocation['attempted']}, completed={allocation['completed']}, triggered={allocation['triggered']}, conversion_ms={allocation.get('conversion_ms')}, hold_s={allocation.get('hold_completed_s')}.",
 f"- Trigger time: {allocation.get('trigger_time')}; reasons: {allocation.get('reasons')}.",
 f"- Recovery: {phases['recovery']['duration_s']}s, {phases['recovery']['sample_count']} samples; back within baseline ranges={recovered}.",
 "","## Quantitative comparison","","| Phase | MemAvailable median / P90 / min / max (MiB) | PSI some avg10 median / P90 (%) | PSI full avg10 median / P90 (%) |","|---|---:|---:|---:|"]
 for name in ("baseline","fp32_allocation","recovery"):
  s=phases[name]
  if not s:lines.append(f"| {name} | not sampled | not sampled | not sampled |");continue
  av=s["MemAvailable_MiB"];so=s["PSI_some_avg10_percent"];fu=s["PSI_full_avg10_percent"]
  lines.append(f"| {name} | {av['median']} / {av['p90']} / {av['min']} / {av['max']} | {so['median']} / {so['p90']} | {fu['median']} / {fu['p90']} |")
 lines += ["","### PSI full avg10 time above thresholds (estimated from sampled intervals)","","| Phase | >1% | >3% | >5% |","|---|---:|---:|---:|"]
 for name in ("baseline","fp32_allocation","recovery"):
  s=phases[name]
  if s:
   t=s["time_above_PSI_full_avg10"];lines.append(f"| {name} | {t['1_percent_seconds_est']}s | {t['3_percent_seconds_est']}s | {t['5_percent_seconds_est']}s |")
  else:lines.append(f"| {name} | n/a | n/a | n/a |")
 lines += ["","### System-wide swap, faults, and reclaim counters","",
 f"- Baseline: swap-in {bd['swap_in_MiB']} MiB; swap-out {bd['swap_out_MiB']} MiB; pgfault {bd.get('pgfault_delta')}; pgmajfault {bd.get('pgmajfault_delta')}.",
 f"- Allocation boundary deltas: {ad}.",
 f"- Recovery: swap-in {rd['swap_in_MiB']} MiB; swap-out {rd['swap_out_MiB']} MiB; pgfault {rd.get('pgfault_delta')}; pgmajfault {rd.get('pgmajfault_delta')}.",
 "- These counters are system-wide and are not attributed to the experiment process without process-specific evidence.",
 "","### Process-level evidence","","- results.json contains PID/name RSS/PSS comparisons between phase boundaries. JSONL samples include Python RSS/PSS, major/minor faults, and top process RSS/PSS snapshots.",
 "- Browser/desktop workload may vary across phases; correlations do not prove exclusive causation.",
 "","## Interpretation","",f"- Baseline pressure detected: {baseline_pressure}.",f"- Material FP32-associated increase by the stated descriptive threshold: {increase}.",f"- Recovery to baseline ranges: {recovered}.",
 "- PSI/swap global shifts are temporal associations unless process-level evidence supports attribution.",f"- Classification rule: {results['interpretation_rule']}.",
 "","## Integrity","",f"- All source and protected hashes unchanged: {integrity}.",
 "- Exact SHA256 values are in hash_verification_before.json and hash_verification_after.json.",
 "","## Artifacts","","- phase_a_baseline.jsonl","- phase_b_fp32_allocation.jsonl (if Phase B entered)","- phase_c_recovery.jsonl",
 "- environment_audit.json","- allocation_release_events.json","- hash_verification_before.json","- hash_verification_after.json","- results.json","- exp3d_memory_diagnostics.py",
 "","**Boundary:** no Backbone + FP32 coexistence, runtime integration, or E2E benchmark was attempted."]
 (ROOT/"report_exp3d.md").write_text("\n".join(lines)+"\n")
 print(json.dumps({"decision":decision,"baseline":phases["baseline"],"allocation":allocation,"recovery":phases["recovery"],"recovered":recovered,"integrity_all_unchanged":integrity,"workspace":str(ROOT)},indent=2))
if __name__=="__main__":
 try:main()
 except BaseException:
  (ROOT/"fatal_error.txt").write_text(traceback.format_exc());raise
