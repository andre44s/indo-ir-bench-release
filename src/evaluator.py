import json
from pathlib import Path

root=Path(__file__).resolve().parent.parent

cache_dir = root / 'eval' / 'cache'
bm25_cache=cache_dir / 'bm25'
colbert_cache=cache_dir / 'colbert'
biencoder_cache=cache_dir / 'biencoder'
slices_cache=cache_dir / 'slices'

results_dir=root / 'eval' / 'results'

def ensure_cache_dirs():
    for d in (bm25_cache,colbert_cache,biencoder_cache,slices_cache,results_dir):
        d.mkdir(parents=True,exist_ok=True)

def run_to_results(run,qrels,assigns,do_bootstrap=True):
    import pytrec_eval
    from src.metrics import metrics, bootstrap_ci
    from src.morph import slice_eval,bootstrap_hl_gap

    ndcg,mrr,r1=metrics(run, qrels)
    overall={'ndcg@10': ndcg, 'mrr': mrr, 'success@1': r1}
    if do_bootstrap:
        overall['bootstrap'] = bootstrap_ci(run, qrels)

    slices=slice_eval(run, qrels, assigns)
    slices['hl_gap'] = bootstrap_hl_gap(run, qrels, assigns)

    ev=pytrec_eval.RelevanceEvaluator(qrels, {'ndcg_cut_10'})
    per_q = ev.evaluate(run)
    per_query_ndcg10 = {qid: round(per_q[qid]['ndcg_cut_10'] * 100, 4) for qid in per_q}

    return {'overall': overall, 'slices': slices, 'per_query_ndcg10': per_query_ndcg10}

def write_result(record,model,benchmark):
    results_dir.mkdir(parents=True, exist_ok=True)
    outf =results_dir / f'{model}_{benchmark}.json'
    with open(outf, 'w') as f:
        json.dump(record,f,indent=2)
    return outf
