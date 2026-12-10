#!/usr/bin/env python3
"""BlenderBench VLM-judge (0-5) best-so-far curves: zero-shot vs agent rounds."""
import json, numpy as np
ag=json.load(open('output/blenderbench/neon_agent/_evaluation/reference_free_intermediate_scores.json'))
ze=json.load(open('data/blenderbench/_evaluation/ref_free_intermediate_scores_gemini_4_neon.json'))
print("VLM judge (0-5, higher better): zero-shot vs agent best-so-far by round (all tasks carried forward)")
for lvl in ('level1','level2','level3'):
    inst=ag.get(lvl,{}).get('instance_details',{}); zi=ze.get(lvl,{}).get('instance_details',{})
    zs=[v.get('round_average') for v in zi.values() if isinstance(v,dict) and v.get('round_average') is not None]
    bs={r:[] for r in range(1,11)}; last=[]; r1=[]; n=0
    for t,rounds in inst.items():
        vals={int(k):v['round_average'] for k,v in rounds.items() if isinstance(v,dict) and 'round_average' in v}
        if not vals: continue
        n+=1; best=None
        for r in range(1,11):
            if r in vals: best=vals[r] if best is None else max(best,vals[r])
            if best is not None: bs[r].append(best)
        last.append(vals[max(vals)]); r1.append(vals[min(vals)])
    print(f"{lvl}: zero={np.mean(zs):.2f} (n={len(zs)}) | agent n={n} r1={np.mean(r1):.2f} best<=3={np.mean(bs[3]):.2f} best<=5={np.mean(bs[5]):.2f} best={np.mean(bs[10]):.2f} last={np.mean(last):.2f}")
    print("   curve: "+" ".join(f"r{r}:{np.mean(bs[r]):.2f}" for r in range(1,11)))
