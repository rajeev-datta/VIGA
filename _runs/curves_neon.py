#!/usr/bin/env python3
"""Best-so-far curves over ALL tasks (carry-forward after a task stops), zero-shot and start-render references.

Reads the evaluators' intermediate_scores.json files. Usage: python _runs/curves_neon.py [--tag neon] [--model gemini-4-neon]
"""
import argparse, json, os, re
import numpy as np
from PIL import Image

def load(p): return json.load(open(p)) if os.path.exists(p) else None

def pl(a, b):
    x = Image.open(a); y = Image.open(b)
    if x.size != y.size: y = y.resize(x.size)
    x = np.asarray(x)[:, :, :3].astype(np.float32)/255; y = np.asarray(y)[:, :, :3].astype(np.float32)/255
    return float(np.mean((x-y)**2))

def start_pl(start_dir, goal_dir):
    v = [pl(f"{start_dir}/{k}", f"{goal_dir}/{k}") for k in ("render1.png", "render2.png") if os.path.exists(f"{start_dir}/{k}") and os.path.exists(f"{goal_dir}/{k}")]
    return float(np.mean(v)) if v else None

def curves(inst, metric, max_r=10):
    """inst: {task: {round: {avg_pl, avg_n_clip}}} -> best-so-far per round over tasks with >=1 valid round."""
    out = {r: [] for r in range(1, max_r+1)}; r1 = []; final = []; nrounds = []
    for t, rounds in inst.items():
        vals = {int(k): v[metric] for k, v in rounds.items() if isinstance(v, dict) and metric in v}
        if not vals: continue
        best = None
        for r in range(1, max_r+1):
            if r in vals: best = vals[r] if best is None else min(best, vals[r])
            if best is not None: out[r].append(best)
        r1.append(vals.get(1, vals[min(vals)])); final.append(best); nrounds.append(max(vals))
    return out, r1, final, nrounds

def table(name, agent_inter, zero_inter, groups, start_ref, metric="avg_pl", zmetric="pl"):
    print(f"\n=== {name}: {metric} (lower is better) ===")
    print(f"{'group':11s} {'n':>3s} {'start':>8s} {'zero':>8s} {'n0':>3s} | {'ag r1':>8s} {'best<=3':>8s} {'best<=5':>8s} {'final':>8s} {'rounds':>6s}")
    for g in groups:
        inst = (agent_inter or {}).get(g, {}).get("instance_details", {})
        bs, r1, final, nr = curves(inst, metric)
        zinst = (zero_inter or {}).get(g, {}).get("instance_details", {})
        zvals = [v.get("avg_" + zmetric, v.get(zmetric)) for v in zinst.values() if isinstance(v, dict) and (("avg_" + zmetric) in v or zmetric in v)]
        zvals = [z for z in zvals if isinstance(z, (int, float))]
        sref = start_ref.get(g)
        f = lambda a: f"{np.mean(a):.4f}" if a else "-"
        print(f"{g:11s} {len(final):>3d} {f(sref) if sref else '-':>8s} {f(zvals):>8s} {len(zvals):>3d} | {f(r1):>8s} {f(bs[3]):>8s} {f(bs[5]):>8s} {f(final):>8s} {np.mean(nr) if nr else 0:>6.1f}")
    print("best-so-far mean by round, all tasks carried forward:")
    for g in groups:
        inst = (agent_inter or {}).get(g, {}).get("instance_details", {})
        bs, *_ = curves(inst, metric)
        if bs[1]: print(f"  {g:11s} " + " ".join(f"r{r}:{np.mean(bs[r]):.4f}" for r in range(1, 11) if bs[r]))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="neon"); ap.add_argument("--model", default="gemini-4-neon"); a = ap.parse_args()
    m = a.model.replace("-", "_").replace(".", "_")
    # BlenderGym
    ag = load(f"output/blendergym/{a.tag}_agent/_evaluation/intermediate_scores.json")
    zi = load(f"data/blendergym/baseline/{m}/_evaluation/intermediate_scores.json") or load(f"data/blendergym/baseline/{m}/_evaluation/overall_scores.json")
    groups = ["blendshape", "geometry", "lighting", "material", "placement"]
    sref = {}
    for d in sorted(os.listdir("data/blendergym")):
        g = re.match(r"[a-z]+", d); 
        if not g or not os.path.isdir(f"data/blendergym/{d}/renders/goal"): continue
        s = start_pl(f"data/blendergym/{d}/renders/start", f"data/blendergym/{d}/renders/goal")
        if s is not None: sref.setdefault(g.group(), []).append(s)
    table("BlenderGym", ag, zi, groups, sref, "avg_pl", "pl")
    table("BlenderGym", ag, zi, groups, {}, "avg_n_clip", "n_clip")
    # BlenderBench
    ag = load(f"output/blenderbench/{a.tag}_agent/_evaluation/intermediate_scores.json")
    zi = load(f"data/blenderbench/_evaluation/ref_based_intermediate_scores_{m}.json") or load(f"data/blenderbench/_evaluation/intermediate_scores_{m}.json")
    sref = {}
    for l in ("level1", "level2", "level3"):
        for t in sorted(os.listdir(f"data/blenderbench/{l}")) if os.path.isdir(f"data/blenderbench/{l}") else []:
            s = start_pl(f"data/blenderbench/{l}/{t}/renders/start", f"data/blenderbench/{l}/{t}/renders/goal")
            if s is not None: sref.setdefault(l, []).append(s)
    table("BlenderBench", ag, zi, ["level1", "level2", "level3"], sref, "avg_pl", "pl")
    table("BlenderBench", ag, zi, ["level1", "level2", "level3"], {}, "avg_n_clip", "n_clip")
    # list of in-flight / zero-round tasks
if __name__ == "__main__": main()
