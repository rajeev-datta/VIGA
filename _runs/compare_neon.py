#!/usr/bin/env python3
"""Summarise zero-shot vs VIGA-agent results for one model tag.

Usage: python _runs/compare_neon.py [--tag neon] [--model gemini-4-neon]
Reads the evaluators' JSON outputs; prints per task-type tables and per-round curves.
"""
import argparse, json, os, sys

def load(p):
    return json.load(open(p)) if os.path.exists(p) else None

def fmt(x, nd=4):
    return "-" if x is None else f"{x:.{nd}f}"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="neon")
    ap.add_argument("--model", default="gemini-4-neon")
    a = ap.parse_args()
    m = a.model.replace("-", "_").replace(".", "_")

    # ---------------- BlenderGym ----------------
    base = load(f"data/blendergym/baseline/{m}/_evaluation/overall_scores.json")
    agent = load(f"output/blendergym/{a.tag}_agent/_evaluation/overall_scores.json")
    print("=== BlenderGym (PL = photometric loss, NC = negative CLIP; lower is better) ===")
    print(f"{'type':11s} {'n0':>3s} {'zero PL':>9s} {'zero NC':>9s} | {'n':>3s} {'r1 PL':>8s} {'r1 NC':>8s} {'best PL':>8s} {'best NC':>8s} {'last PL':>8s} {'last NC':>8s}")
    types = sorted(set((base or {}).keys()) | set((agent or {}).keys()))
    for t in types:
        b = (base or {}).get(t) or {}
        g = (agent or {}).get(t) or {}
        r1 = (g.get("per_round") or {}).get("1") or {}
        print(f"{t:11s} {b.get('num_instances','-'):>3} {fmt(b.get('best_pl', b.get('avg_pl'))):>9s} {fmt(b.get('best_n_clip', b.get('avg_n_clip'))):>9s} | "
              f"{g.get('num_instances','-'):>3} {fmt(r1.get('avg_pl')):>8s} {fmt(r1.get('avg_n_clip')):>8s} "
              f"{fmt(g.get('best_pl')):>8s} {fmt(g.get('best_n_clip')):>8s} {fmt(g.get('last_round_pl')):>8s} {fmt(g.get('last_round_n_clip')):>8s}")
    if agent:
        print("\nper-round mean over instances that reached that round (PL / NC / n):")
        for t in types:
            pr = ((agent.get(t) or {}).get("per_round") or {})
            if pr:
                row = "  ".join(f"r{k}:{fmt(v['avg_pl'],3)}/{fmt(v['avg_n_clip'],3)}/{v['num_instances']}" for k, v in sorted(pr.items(), key=lambda kv: int(kv[0])))
                print(f"  {t:11s} {row}")

    # ---------------- BlenderBench ----------------
    print("\n=== BlenderBench (levels 1-3; PL/NC lower is better, VLM 0-5 higher is better) ===")
    bb_base = load(f"data/blenderbench/_evaluation/ref_based_overall_scores_{m}.json")
    bb_base_free = load(f"data/blenderbench/_evaluation/ref_free_overall_scores_{m}.json")
    bb_agent = load(f"output/blenderbench/{a.tag}_agent/_evaluation/overall_scores.json")
    bb_agent_free = load(f"output/blenderbench/{a.tag}_agent/_evaluation/reference_free_overall_scores.json")
    bb_agent_r1 = load(f"output/blenderbench/{a.tag}_agent/_evaluation/round1_scores_summary.json")
    levels = sorted(set((bb_base or {}).keys()) | set((bb_agent or {}).keys()))

    def vlm_of(d, lvl):
        if not d: return None
        x = d.get(lvl) or {}
        for k in ("average_best_score", "average_score", "avg_score", "average"):
            if isinstance(x.get(k), (int, float)): return x[k]
        return None

    print(f"{'level':7s} {'zero PL':>9s} {'zero NC':>9s} {'zero VLM':>9s} | {'r1 PL':>8s} {'r1 NC':>8s} {'best PL':>8s} {'best NC':>8s} {'best VLM':>9s} {'r1 VLM':>7s}")
    for l in levels:
        b = (bb_base or {}).get(l) or {}
        g = (bb_agent or {}).get(l) or {}
        r1 = (g.get("per_round") or {}).get("1") or {}
        r1v = None
        if bb_agent_r1:
            x = bb_agent_r1.get("by_level", bb_agent_r1).get(l)
            if isinstance(x, dict):
                r1v = x.get("average") or x.get("avg") or x.get("mean")
            elif isinstance(x, (int, float)):
                r1v = x
        print(f"{l:7s} {fmt(b.get('best_pl')):>9s} {fmt(b.get('best_n_clip')):>9s} {fmt(vlm_of(bb_base_free, l),2):>9s} | "
              f"{fmt(r1.get('avg_pl')):>8s} {fmt(r1.get('avg_n_clip')):>8s} {fmt(g.get('best_pl')):>8s} {fmt(g.get('best_n_clip')):>8s} "
              f"{fmt(vlm_of(bb_agent_free, l),2):>9s} {fmt(r1v,2):>7s}")
    if bb_agent:
        print("\nper-round mean (PL / NC / n):")
        for l in levels:
            pr = ((bb_agent.get(l) or {}).get("per_round") or {})
            if pr:
                row = "  ".join(f"r{k}:{fmt(v['avg_pl'],3)}/{fmt(v['avg_n_clip'],3)}/{v.get('num_instances','?')}" for k, v in sorted(pr.items(), key=lambda kv: int(kv[0])))
                print(f"  {l:7s} {row}")

if __name__ == "__main__":
    main()
