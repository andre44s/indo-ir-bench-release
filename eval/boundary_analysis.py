import sys,json,argparse,functools
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.data import load_full,load_tydi
from src.morph import (load_or_build_slices,has_reduplication,has_circumfix,
                       has_codemix, short_query, query_length)

print=functools.partial(print,flush=True)

root=Path(__file__).resolve().parent.parent
results_dir=root / 'eval' / 'results'

setups = ['bm25','bm25_nostem',
          'lazarus_e5_small','mcontriever','lazarus_nusabert_large',
          'me5_large','bge_m3_dense','bge_m3_sparse',
          'jina_colbert_v2','colbert_xm',
          'openai_te3_small','openai_te3_large','voyage_3_large','cohere_embed_v4']

def load_pq(model, benchmark):
    fp=results_dir / f'{model}_{benchmark}.json'
    if not fp.exists():
        return None
    d = json.loads(fp.read_text())
    return d.get('per_query_ndcg10')

def feature_funcs(stemmer):
    return {
        'reduplication': lambda q: has_reduplication(q),
        'circumfix':     lambda q: has_circumfix(q, stemmer),
        'codemix':       lambda q: has_codemix(q),
        'short':         lambda q: short_query(q),
    }

def gap_with_ci(pq,assigns,qids_in,seed=42,n_boot=1000):
    lo = [q for q in qids_in if assigns.get(q) == 'LOW' and q in pq]
    hi = [q for q in qids_in if assigns.get(q) == 'HIGH' and q in pq]
    if len(lo) < 10 or len(hi) < 10:
        return None
    a=np.array([pq[q] for q in lo])
    b = np.array([pq[q] for q in hi])
    gap=b.mean() - a.mean()
    rng = np.random.RandomState(seed)
    boots = np.empty(n_boot)
    for i in range(n_boot):
        ia = rng.randint(0, len(a), size=len(a))
        ib = rng.randint(0, len(b), size=len(b))
        boots[i]=b[ib].mean() - a[ia].mean()
    ci_lo=float(np.percentile(boots, 2.5))
    ci_hi=float(np.percentile(boots, 97.5))
    p = 2 * min((boots <= 0).mean(),(boots >= 0).mean())
    sig=(ci_lo > 0 and ci_hi > 0) or (ci_lo < 0 and ci_hi < 0)
    return {
        'n_low': len(lo), 'n_high': len(hi),
        'gap': round(float(gap), 2),
        'ci95': [round(ci_lo, 2), round(ci_hi, 2)],
        'p_raw': round(float(p), 4),
        'sig': bool(sig),
    }

def holm_bonferroni(pvals, alpha=0.05):
    #returns adjusted p-values (same length, same order as input)
    m=len(pvals)
    order=sorted(range(m), key=lambda i: pvals[i])
    adj = [1.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        v = (m - rank) * pvals[i]
        if v > 1.0:
            v = 1.0
        running = max(running, v)
        adj[i]=running
    return adj

def benjamini_hochberg(pvals):
    #fdr control, step-up. returns adjusted p-values in original order.
    m = len(pvals)
    order=sorted(range(m), key=lambda i: pvals[i])
    adj=[1.0] * m
    prev=1.0
    for rank in range(m - 1, -1, -1):
        i = order[rank]
        v = pvals[i] * m / (rank + 1)
        if v > 1.0:
            v=1.0
        prev=min(prev,v)
        adj[i]=prev
    return adj

def overall_in_group(pq, qids_in):
    vals = [pq[q] for q in qids_in if q in pq]
    if not vals:
        return None
    return round(float(np.mean(vals)), 2)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--benchmark', default='miracl')
    args = p.parse_args()

    if args.benchmark == 'miracl':
        queries, _, _, _ = load_full()
        slice_bench='miracl'
    else:
        queries,_,_,_ = load_tydi()
        slice_bench = 'tydi'

    assigns = load_or_build_slices(slice_bench)

    from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
    stemmer_obj=StemmerFactory().create_stemmer()
    stem_cache = {}
    def stem(w):
        if w not in stem_cache:
            stem_cache[w]=stemmer_obj.stem(w)
        return stem_cache[w]

    feats=feature_funcs(stem)

    qids_by_feat={f: {'with': [], 'without': []} for f in feats}
    feat_counts = {f: 0 for f in feats}
    for qid, q in queries.items():
        for fname,ff in feats.items():
            if ff(q):
                qids_by_feat[fname]['with'].append(qid)
                feat_counts[fname] += 1
            else:
                qids_by_feat[fname]['without'].append(qid)

    print(f'\nqueries with feature ({args.benchmark}, n={len(queries)}):')
    for f,n in feat_counts.items():
        print(f'  {f:14s} {n:5d}  ({100*n/len(queries):.1f}%)')

    out = {'benchmark': args.benchmark, 'n_queries': len(queries),
           'feature_counts': feat_counts, 'analysis': {}}

    for setup in setups:
        pq = load_pq(setup, args.benchmark)
        if pq is None:
            continue
        out['analysis'][setup] = {}
        for fname in feats:
            row={}
            for side in ('with', 'without'):
                qids_in=qids_by_feat[fname][side]
                row[side]={
                    'n': len(qids_in),
                    'mean_ndcg': overall_in_group(pq, qids_in),
                    'hl_gap': gap_with_ci(pq, assigns, qids_in),
                }
            out['analysis'][setup][fname]=row

    family=[]
    for setup in out['analysis']:
        for fname in feats:
            g=out['analysis'][setup][fname]['with']['hl_gap']
            if g is not None:
                family.append((setup, fname, g['p_raw'], g))
    pvals = [t[2] for t in family]
    adj_holm = holm_bonferroni(pvals, alpha=0.05)
    adj_bh = benjamini_hochberg(pvals)
    for (setup, fname, _, g), p_h, p_b in zip(family, adj_holm, adj_bh):
        g['p_holm']=round(float(p_h), 4)
        g['p_bh']=round(float(p_b), 4)
        g['sig_holm']=bool(p_h < 0.05)
        g['sig_bh'] = bool(p_b < 0.05)
    out['multiple_comparisons']={
        'methods': ['holm-bonferroni (FWER)', 'benjamini-hochberg (FDR)'],
        'family_size': len(family),
        'alpha': 0.05,
    }

    outf=results_dir / f'boundary_analysis_{args.benchmark}.json'
    outf.write_text(json.dumps(out, indent=2))
    print(f'\nsaved {outf}')
    print(f'holm-bonferroni applied across {len(family)} tests, alpha=0.05')

    print(f'\nmean ndcg drop (with-feature - without-feature) per model:')
    head=f'{"model":<24}' + ''.join(f'{f:>14s}' for f in feats)
    print(head)
    print('-'*len(head))
    for setup in setups:
        if setup not in out['analysis']:
            continue
        row = f'{setup:<24}'
        for f in feats:
            blk = out['analysis'][setup][f]
            mw=blk['with']['mean_ndcg']; mn = blk['without']['mean_ndcg']
            if mw is None or mn is None:
                row += f'{"-":>14s}'
            else:
                row += f'{(mw-mn):>+14.2f}'
        print(row)

    print(f'\nH-L gap within "WITH feature" subset:')
    for setup in setups:
        if setup not in out['analysis']:
            continue
        for f in feats:
            g = out['analysis'][setup][f]['with']['hl_gap']
            if g is None:
                continue
            mark = ''
            if g.get('sig_holm'):
                mark = '  HOLM-SIG'
            elif g.get('sig_bh'):
                mark = '  BH-SIG'
            elif g['sig']:
                mark = '  raw-sig'
            print(f'  {setup:<24} {f:<14s} n_lo={g["n_low"]:3d} n_hi={g["n_high"]:3d}  gap={g["gap"]:+6.2f}  p_raw={g["p_raw"]:.4f}  p_holm={g.get("p_holm",1.0):.4f}  p_bh={g.get("p_bh",1.0):.4f}{mark}')

if __name__ == '__main__':
    main()
