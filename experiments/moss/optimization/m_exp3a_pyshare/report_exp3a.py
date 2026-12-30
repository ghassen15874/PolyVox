#!/usr/bin/env python3
"""Aggregate M-Exp 3A JSON outputs into a Markdown report. Standard library only."""
import argparse, json, glob, os, statistics
from pathlib import Path

def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)

def fmt(x, digits=3):
    if x is None: return "N/A"
    if isinstance(x, (int, float)): return f"{x:.{digits}f}"
    return str(x)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    root = Path(args.results_dir)
    files = sorted(root.glob("*.json"))
    docs = []
    for p in files:
        try:
            docs.append((p.name, load_json(p)))
        except Exception as e:
            print(f"Skipping {p}: {e}")
    lines = [
        "# M-Exp 3A — LM Head Experimental Report",
        "",
        "## Scope and integrity",
        "",
        "This report aggregates the JSON files found in the results directory. "
        "It does not infer missing measurements or treat unexecuted experiments as successful.",
        "",
        "## Input files",
        ""
    ]
    for name, _ in docs:
        lines.append(f"- `{name}`")
    lines += ["", "## Baseline and CPU thread results", "",
              "| Run | Candidate | Median (ms) | Mean (ms) | P90 (ms) | Peak RSS (MiB) |",
              "|---|---|---:|---:|---:|---:|"]
    for name, d in docs:
        if "matvec" in d:
            s = d["matvec"]
            lines.append(f"| {name} | {d.get('candidate','unknown')} | {fmt(s.get('median_ms'))} | "
                         f"{fmt(s.get('mean_ms'))} | {fmt(s.get('p90_ms'))} | {fmt(d.get('peak_rss_mib'))} |")
        for r in d.get("results", []):
            s = r.get("matvec", {})
            lines.append(f"| {name} / {r.get('child_thread_count')}T | {r.get('candidate','unknown')} | "
                         f"{fmt(s.get('median_ms'))} | {fmt(s.get('mean_ms'))} | {fmt(s.get('p90_ms'))} | "
                         f"{fmt(r.get('peak_rss_mib'))} |")
    lines += ["", "## Precision candidates", "",
              "| Run | Candidate | Median (ms) | Max abs error | Cosine | Top-1 | Top-5 overlap | Peak RSS (MiB) |",
              "|---|---|---:|---:|---:|---|---:|---:|"]
    for name, d in docs:
        for c in d.get("candidates", []):
            lines.append(f"| {name} | {c.get('candidate')} | {fmt(c.get('latency',{}).get('median_ms'))} | "
                         f"{fmt(c.get('max_abs_error'))} | {fmt(c.get('cosine_similarity'),6)} | "
                         f"{c.get('top1_agreement')} | {c.get('top5_overlap')} | {fmt(c.get('peak_rss_mib'))} |")
    lines += ["", "## Blocked projection", "",
              "| Run | Block rows | Median (ms) | Top-1 agreement | Peak RSS (MiB) |",
              "|---|---:|---:|---|---:|"]
    for name, d in docs:
        for c in d.get("blocked_candidates", []):
            lines.append(f"| {name} | {c.get('block_rows')} | {fmt(c.get('latency',{}).get('median_ms'))} | "
                         f"{c.get('top1_agreement')} | {fmt(c.get('peak_rss_mib'))} |")
    lines += [
        "",
        "## Interpretation rules",
        "",
        "- Do not compare cold first-touch timing with steady-state timing.",
        "- Compare thread configurations using their separate child-process runs.",
        "- A precision candidate is not acceptable based on speed alone; inspect all numerical metrics.",
        "- Blocked projection preserves global argmax only if `top1_agreement` is true.",
        "- This report does not establish end-to-end TTS quality or AR parity.",
        "- GPU offload is not evaluated by this CPU-only report.",
        "",
        "## Decision",
        "",
        "Pending engineering review. No automatic promotion is performed.",
        ""
    ]
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {args.output}")

if __name__ == "__main__":
    main()
