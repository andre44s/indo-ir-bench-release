import sys,json,argparse,functools
import numpy as np
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from src.morph import load_or_build_slices

print = functools.partial(print, flush=True)

root = Path(__file__).resolve().parent.parent
results_dir=root / 'eval' / 'results'

neural_setups = [
    'lazarus_e5_small','mcontriever','lazarus_nusabert_large',
    'me5_large','bge_m3_dense','bge_m3_sparse','jina_colbert_v2','colbert_xm',
    'openai_te3_small','openai_te3_large','voyage_3_large','cohere_embed_v4',
]
reference='bm25_nostem'

def load_per_query(model,benchmark):
    fp = results_dir / f'{model}_{benchmark}.json'
    if not fp.exists():
        return None
    d=json.loads(fp.read_text())
    pq = d.get('per_query_ndcg10')
    if not pq:
        return None
    return pq

def paired_test(a_pq,b_pq,assigns,n_boot=1000,seed=42):
    qids = sorted(set(a_pq) & set(b_pq) & set(assigns))
    lo_ids=[q for q in qids if assigns[q] == 'LOW']
    hi_ids=[q for q in qids if assigns[q] == 'HIGH']

    a_lo=np.array([a_pq[q] for q in lo_ids])
    a_hi=np.array([a_pq[q] for q in hi_ids])
    b_lo=np.array([b_pq[q] for q in lo_ids])
    b_hi = np.array([b_pq[q] for q in hi_ids])

    gap_a=a_hi.mean() - a_lo.mean()
    gap_b = b_hi.mean() - b_lo.mean()
    diff = gap_a - gap_b

    rng=np.random.RandomState(seed)
    n_lo=len(lo_ids); n_hi = len(hi_ids)
    boot = np.empty(n_boot)
    for i in range(n_boot):
        ilo = rng.randint(0,n_lo,size=n_lo)
        ihi = rng.randint(0, n_hi, size=n_hi)
        g_a=a_hi[ihi].mean() - a_lo[ilo].mean()
        g_b = b_hi[ihi].mean() - b_lo[ilo].mean()
        boot[i] = g_a - g_b

    ci_lo=float(np.percentile(boot,2.5))
    ci_hi = float(np.percentile(boot,97.5))
    p = 2 * min((boot <= 0).mean(),(boot >= 0).mean())
    sig = (ci_lo > 0 and ci_hi > 0) or (ci_lo < 0 and ci_hi < 0)
    return {
        'gap_setup': round(float(gap_a), 2),
        'gap_reference': round(float(gap_b), 2),
        'diff': round(float(diff), 2),
        'ci95': [round(ci_lo, 2), round(ci_hi, 2)],
        'p_value': round(float(p), 4),
        'significant': bool(sig),
        'n_low': n_lo,
        'n_high': n_hi,
    }

#corpus-level effect of the indonesian stemmer: stemmed bm25 vs de-stemmed, paired over ALL queries
#(complements the per-slice H-L gap, which only localizes the effect on miracl)
def overall_stemming(n_boot=2000, seed=42):
    out = {'method': 'paired bootstrap over all queries, stemmed bm25 minus de-stemmed bm25, ndcg@10',
           'n_boot': n_boot, 'seed': seed, 'benchmarks': {}}
    for bench in ['miracl', 'tydi']:
        a = load_per_query('bm25', bench)         #stemmed (lucene indonesian analyzer)
        b = load_per_query('bm25_nostem', bench)  #de-stemmed
        qids = sorted(set(a) & set(b))
        av = np.array([a[q] for q in qids]); bv = np.array([b[q] for q in qids])
        scale = 1.0 if av.mean() > 1.5 else 100.0  #scores already on a 0-100 scale
        diff = (av - bv) * scale
        rng = np.random.RandomState(seed)
        boot = np.array([diff[rng.randint(0, len(diff), len(diff))].mean() for _ in range(n_boot)])
        lo, hi = np.percentile(boot, [2.5, 97.5])
        r = {'n_queries': len(qids),
             'stemmed_ndcg10': round(float(av.mean() * scale), 2),
             'destemmed_ndcg10': round(float(bv.mean() * scale), 2),
             'delta': round(float(diff.mean()), 2),
             'ci95': [round(float(lo), 2), round(float(hi), 2)],
             'p_value': round(float(2 * min((boot <= 0).mean(), (boot >= 0).mean())), 4)}
        out['benchmarks'][bench] = r
        print(f"{bench:7s} stemmed {r['stemmed_ndcg10']}  de-stemmed {r['destemmed_ndcg10']}  "
              f"delta {r['delta']:+}  95% CI {r['ci95']}  p={r['p_value']}")
    outf = results_dir / 'stemming_overall.json'
    outf.write_text(json.dumps(out, indent=2))
    print(f'wrote {outf}')

#stemmer localization by slice: stemmed vs de-stemmed bm25 H-L diff-in-diff, isolates the stemmer's
#slice-differential effect (removes baseline HIGH difficulty); localizes on BOTH benchmarks, unlike -10.23.
def stemmer_localization(n_boot=2000, seed=42):
    out = {'method': 'paired bootstrap diff-in-diff, (stemmed bm25 H-L) - (de-stemmed bm25 H-L), ndcg@10',
           'n_boot': n_boot, 'seed': seed, 'benchmarks': {}}
    for bench in ['miracl', 'tydi']:
        a = load_per_query('bm25', bench)         #stemmed
        b = load_per_query('bm25_nostem', bench)  #de-stemmed
        assigns = load_or_build_slices(bench)
        r = paired_test(a, b, assigns, n_boot=n_boot, seed=seed)
        qids = sorted(set(a) & set(b) & set(assigns))
        loi = [q for q in qids if assigns[q] == 'LOW']; hii = [q for q in qids if assigns[q] == 'HIGH']
        r['stemmed_HL'] = r.pop('gap_setup'); r['destemmed_HL'] = r.pop('gap_reference')
        r['gain_low'] = round(sum(a[q] - b[q] for q in loi) / len(loi), 2)
        r['gain_high'] = round(sum(a[q] - b[q] for q in hii) / len(hii), 2)
        out['benchmarks'][bench] = r
        print(f"{bench:7s} stemmed H-L {r['stemmed_HL']:+}  de-stemmed H-L {r['destemmed_HL']:+}  "
              f"diff-in-diff {r['diff']:+}  95% CI {r['ci95']}  p={r['p_value']}  "
              f"slice-gain LOW {r['gain_low']:+} HIGH {r['gain_high']:+}")
    outf = results_dir / 'stemmer_localization.json'
    outf.write_text(json.dumps(out, indent=2))
    print(f'wrote {outf}')

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--benchmark', default='miracl')
    p.add_argument('--n_boot', type=int, default=1000)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--overall_stemming', action='store_true')
    p.add_argument('--stemmer_localization', action='store_true')
    args=p.parse_args()

    if args.overall_stemming:
        overall_stemming(seed=args.seed)
        return

    if args.stemmer_localization:
        stemmer_localization(seed=args.seed)
        return

    slice_bench = 'miracl' if args.benchmark.startswith('miracl') else 'tydi'
    assigns=load_or_build_slices(slice_bench)

    ref_pq = load_per_query(reference,args.benchmark)
    if ref_pq is None:
        print(f'error: missing per_query_ndcg10 for {reference} on {args.benchmark}')
        print(f'  re-run via run_all.py to regenerate result JSONs with per-query block')
        sys.exit(1)

    results = {}
    print(f'paired bootstrap vs {reference} on {args.benchmark}, n_boot={args.n_boot}, seed={args.seed}\n')
    print(f'{"setup":<26} {"gap":>7} {"ref_gap":>8} {"diff":>7} {"ci95":>22} {"p":>7} {"sig":>5}')
    print('-'*90)
    for setup in neural_setups:
        pq=load_per_query(setup,args.benchmark)
        if pq is None:
            print(f'{setup:<26} (missing per_query data, skip)')
            continue
        r = paired_test(pq, ref_pq, assigns, n_boot=args.n_boot, seed=args.seed)
        results[setup]=r
        sig_mark = '✓' if r['significant'] else '✗'
        ci_str = f'[{r["ci95"][0]:+.2f}, {r["ci95"][1]:+.2f}]'
        print(f'{setup:<26} {r["gap_setup"]:>+7.2f} {r["gap_reference"]:>+8.2f} {r["diff"]:>+7.2f} {ci_str:>22} {r["p_value"]:>7.4f} {sig_mark:>5}')

    out={
        'benchmark': args.benchmark,
        'reference': reference,
        'method': 'paired bootstrap (sakai 2006), resample lo/hi query ids with replacement, paired across setups',
        'statistic': 'diff = gap(setup) - gap(reference), where gap = hi_mean - lo_mean ndcg@10',
        'n_boot': args.n_boot,
        'seed': args.seed,
        'comparisons': results,
    }
    outf =results_dir / f'paired_bootstrap_{args.benchmark}.json'
    outf.write_text(json.dumps(out, indent=2))
    print(f'\nsaved {outf}')

if __name__ == '__main__':
    main()
