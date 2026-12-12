import sys,json,argparse,functools,re
import numpy as np
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from src.data import load_full,load_tydi
from src.morph import load_or_build_slices

print = functools.partial(print,flush=True)

root = Path(__file__).resolve().parent.parent
results_dir=root / 'eval' / 'results'

setups=['bm25','bm25_nostem',
          'lazarus_e5_small','mcontriever','lazarus_nusabert_large',
          'me5_large','bge_m3_dense','bge_m3_sparse',
          'jina_colbert_v2','colbert_xm',
          'openai_te3_small','openai_te3_large','voyage_3_large','cohere_embed_v4']

def length_bin(q):
    n = len(re.findall(r'[a-zA-Z]+', q))
    if n <= 3:
        return 'short'
    elif n <= 6:
        return 'medium'
    return 'long'

def load_pq(model,benchmark):
    fp = results_dir / f'{model}_{benchmark}.json'
    if not fp.exists():
        return None
    return json.loads(fp.read_text()).get('per_query_ndcg10')

def gap(pq,assigns,qids_in,seed=42,n_boot=1000):
    lo=[q for q in qids_in if assigns.get(q) == 'LOW' and q in pq]
    hi = [q for q in qids_in if assigns.get(q) == 'HIGH' and q in pq]
    if len(lo) < 10 or len(hi) < 10:
        return None
    a=np.array([pq[q] for q in lo]); b = np.array([pq[q] for q in hi])
    g=b.mean() - a.mean()
    rng = np.random.RandomState(seed)
    boot=np.empty(n_boot)
    for i in range(n_boot):
        boot[i]=b[rng.randint(0,len(b),len(b))].mean() - a[rng.randint(0,len(a),len(a))].mean()
    lo_ci=float(np.percentile(boot,2.5)); hi_ci = float(np.percentile(boot,97.5))
    return {'n_low': len(lo), 'n_high': len(hi), 'gap': round(float(g),2),
            'ci95': [round(lo_ci,2), round(hi_ci,2)],
            'sig': bool((lo_ci>0 and hi_ci>0) or (lo_ci<0 and hi_ci<0))}

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--benchmark', default='miracl', choices=['miracl','tydi'])
    args = p.parse_args()

    if args.benchmark == 'miracl':
        queries,_,_,_ = load_full()
        assigns = load_or_build_slices('miracl')
    else:
        queries,_,_,_ = load_tydi()
        assigns=load_or_build_slices('tydi')

    qbin = {qid: length_bin(q) for qid,q in queries.items()}
    bins=['short','medium','long']
    from collections import Counter
    counts=Counter(qbin.values())
    print(f'{args.benchmark} length bins: ' + ', '.join(f'{b}={counts[b]}' for b in bins))

    out = {'benchmark': args.benchmark,
           'bins': {'short':'1-3 words','medium':'4-6 words','long':'7+ words'},
           'bin_counts': dict(counts), 'analysis': {}}

    print(f'\nH-L gap by length bin (each cell: gap [ci]):')
    head = f'{"setup":<24}' + ''.join(f'{b:>22}' for b in bins)
    print(head); print('-'*len(head))
    for s in setups:
        pq = load_pq(s, args.benchmark)
        if pq is None:
            continue
        out['analysis'][s] = {}
        cells = []
        for b in bins:
            qids_in = [q for q in qbin if qbin[q] == b]
            g=gap(pq, assigns, qids_in)
            out['analysis'][s][b]=g
            if g is None:
                cells.append('(n<10)')
            else:
                cells.append(f'{g["gap"]:+.2f}{"*" if g["sig"] else ""}')
        print(f'{s:<24}' + ''.join(f'{c:>22}' for c in cells))

    outf=results_dir / f'length_stratification_{args.benchmark}.json'
    outf.write_text(json.dumps(out,indent=2))
    print(f'\nsaved {outf}')

if __name__ == '__main__':
    main()
