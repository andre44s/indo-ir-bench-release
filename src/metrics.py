import numpy as np
import pytrec_eval

def metrics(run, qrels):
    ev=pytrec_eval.RelevanceEvaluator(qrels,{'ndcg_cut_10','recip_rank'})
    out = ev.evaluate(run)
    ndcg = np.mean([v['ndcg_cut_10'] for v in out.values()]) * 100
    mrr=np.mean([v['recip_rank'] for v in out.values()])*100
    hits=[]
    for qid in run:
        if qid not in qrels:
            continue
        if not run[qid]:
            hits.append(0.0)
            continue
        best = max(run[qid], key=run[qid].get)
        h = 0.0
        if qrels[qid].get(best, 0) > 0:
            h = 1.0
        hits.append(h)
    r1 = 0.0
    if hits:
        r1 = np.mean(hits) * 100
    return round(ndcg, 2), round(mrr, 2), round(r1, 2)

def bootstrap_ci(run, qrels, n_boot=1000, seed=42):
    rng = np.random.RandomState(seed)
    ev=pytrec_eval.RelevanceEvaluator(qrels, {'ndcg_cut_10','recip_rank'})
    per_q = ev.evaluate(run)

    qids = list(per_q.keys())
    ndcgs = np.array([per_q[q]['ndcg_cut_10'] for q in qids]) * 100
    mrrs = np.array([per_q[q]['recip_rank'] for q in qids])*100
    n = len(qids)

    boot_ndcg = np.empty(n_boot)
    boot_mrr = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.randint(0, n, size=n)
        boot_ndcg[i] = ndcgs[idx].mean()
        boot_mrr[i] = mrrs[idx].mean()

    return {
        'ndcg@10_mean': round(float(ndcgs.mean()), 2),
        'ndcg@10_ci95': [round(float(np.percentile(boot_ndcg, 2.5)),2),
                         round(float(np.percentile(boot_ndcg, 97.5)),2)],
        'mrr_mean': round(float(mrrs.mean()), 2),
        'mrr_ci95': [round(float(np.percentile(boot_mrr, 2.5)),2),
                     round(float(np.percentile(boot_mrr, 97.5)),2)],
    }
