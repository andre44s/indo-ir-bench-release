import sys, json, functools
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.morph import load_or_build_slices, _mismatch_ratios, terciles

print = functools.partial(print, flush=True)
root = Path(__file__).resolve().parent.parent
R = root / 'eval' / 'results'

#second-stemmer robustness check: re-derive the slices with simplemma (lexicon-lookup, a genuinely
#different paradigm from sastrawi confix-stripping) and re-read the cached per-query nDCG@10.
neural = ['lazarus_e5_small','mcontriever','lazarus_nusabert_large','me5_large','bge_m3_dense',
          'bge_m3_sparse','jina_colbert_v2','colbert_xm','openai_te3_small','openai_te3_large',
          'voyage_3_large','cohere_embed_v4']

def simplemma_slices(benchmark):
    ratios = _mismatch_ratios(benchmark, 'simplemma')
    assigns = terciles({q: round(r, 3) for q, (r, _) in ratios.items()})  # rounded like the sastrawi slices
    degenerate = sum(1 for q in ratios if ratios[q][1] == 0)
    return assigns, len(assigns), degenerate

def per_query(model, benchmark):
    pq = json.loads((R / f'{model}_{benchmark}.json').read_text())['per_query_ndcg10']
    vals = list(pq.values())
    scale = 1.0 if np.mean(vals) > 1.5 else 100.0
    return {q: v * scale for q, v in pq.items()}

def hl(pq, assigns, n_boot=1000, seed=42):
    lo = np.array([pq[q] for q in pq if assigns.get(q) == 'LOW'])
    hi = np.array([pq[q] for q in pq if assigns.get(q) == 'HIGH'])
    gap = hi.mean() - lo.mean()
    rng = np.random.RandomState(seed)
    boot = np.array([hi[rng.randint(0, len(hi), len(hi))].mean() - lo[rng.randint(0, len(lo), len(lo))].mean()
                     for _ in range(n_boot)])
    cl, ch = np.percentile(boot, 2.5), np.percentile(boot, 97.5)
    return round(float(gap), 2), [round(float(cl), 2), round(float(ch), 2)], bool((cl > 0) == (ch > 0))

def main():
    out = {'method': 'slices re-derived with simplemma (greedy, lexicon-lookup) vs the paper Sastrawi slices; '
           'per-query nDCG@10 reused from cache (no retrieval)', 'benchmarks': {}}
    for bench in ['miracl', 'tydi']:
        sm, n, degen = simplemma_slices(bench)
        sas = load_or_build_slices(bench)
        common = [q for q in sm if q in sas]
        agree = sum(1 for q in common if sm[q] == sas[q]) / len(common)
        print(f"\n=== {bench}: {n} queries, {degen} with zero shared roots; "
              f"tercile agreement with Sastrawi = {100*agree:.0f}% ===")
        rows = {}
        for setup in ['bm25', 'bm25_nostem'] + neural:
            try:
                g, ci, sig = hl(per_query(setup, bench), sm)
            except FileNotFoundError:
                continue
            rows[setup] = {'gap': g, 'ci95': ci, 'significant': sig}
            tag = 'SIG' if sig else 'ns'
            print(f"  {setup:24s} H-L={g:+7.2f}  CI={str(ci):>16}  {tag}")
        neural_ns = all(not rows[s]['significant'] for s in neural if s in rows)
        control_sig = rows.get('bm25_nostem', {}).get('significant', False)
        out['benchmarks'][bench] = {'n_queries': n, 'zero_shared_roots': degen,
                                    'tercile_agreement_with_sastrawi': round(agree, 3),
                                    'all_neural_nonsignificant': neural_ns,
                                    'control_significant': control_sig, 'setups': rows}
        print(f"  -> all 12 neural non-significant: {neural_ns} | de-stemmed control significant: {control_sig}")
    (R / 'stemmer_sensitivity.json').write_text(json.dumps(out, indent=2))
    print(f"\nwrote {R / 'stemmer_sensitivity.json'}")

if __name__ == '__main__':
    main()
