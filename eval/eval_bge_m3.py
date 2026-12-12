import sys,json,time,argparse,functools
import numpy as np
import torch
from pathlib import Path
from tqdm import tqdm
from collections import defaultdict

sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from src.data import load_small,load_tydi,load_full
from src.metrics import metrics,bootstrap_ci
from src.efficiency import peak_vram_mb

print=functools.partial(print,flush=True)

root=Path(__file__).resolve().parent.parent

def retrieve_dense(q_embs,d_embs,docids,qids,k=100):
    run={}
    d_t = torch.from_numpy(d_embs).cuda()
    qchunk=100
    for qi in tqdm(range(0,len(qids),qchunk), desc='dense retrieve'):
        qe = min(qi+qchunk, len(qids))
        q_t = torch.from_numpy(q_embs[qi:qe]).cuda()
        scores = (q_t @ d_t.T).cpu().numpy()
        for i in range(qe-qi):
            s = scores[i]
            idx=np.argsort(s)[::-1][:k]
            run[qids[qi+i]] = {docids[j]: float(s[j]) for j in idx}
    del d_t
    torch.cuda.empty_cache()
    return run

def dense_topk(q_embs,d_embs,qids,topk=1000):
    cands={}
    d_t=torch.from_numpy(d_embs).cuda()
    qchunk=100
    for qi in tqdm(range(0,len(qids),qchunk), desc='dense prefilter'):
        qe = min(qi+qchunk,len(qids))
        q_t=torch.from_numpy(q_embs[qi:qe]).cuda()
        scores=(q_t @ d_t.T).cpu().numpy()
        for i in range(qe-qi):
            cands[qids[qi+i]] = np.argsort(scores[i])[::-1][:topk].tolist()
    del d_t
    torch.cuda.empty_cache()
    return cands

def build_inv_idx(d_weights,docids):
    inv=defaultdict(list)
    for di,did in enumerate(docids):
        for token,weight in d_weights[di].items():
            inv[token].append((di,weight))
    return inv

def retrieve_sparse(q_weights, d_weights, docids, qids, k=100):
    inv=build_inv_idx(d_weights, docids)
    run={}
    for qi,qid in enumerate(tqdm(qids, desc='sparse retrieve')):
        scores=defaultdict(float)
        for token,qw in q_weights[qi].items():
            if token in inv:
                for di,dw in inv[token]:
                    scores[di] += qw*dw
        if scores:
            top = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:k]
            run[qid] = {docids[di]: float(sc) for di,sc in top}
        else:
            run[qid] = {}
    return run

def retrieve_colbert(q_vecs,d_vecs,docids,qids,k=100,candidates=None):
    run={}
    for qi in tqdm(range(len(qids)), desc='colbert retrieve'):
        qid=qids[qi]
        q=torch.from_numpy(q_vecs[qi]).cuda()
        pool = candidates[qid] if candidates else range(len(docids))
        scores={}
        for di in pool:
            d = torch.from_numpy(d_vecs[di]).cuda()
            sim=q @ d.T
            scores[di] = float(sim.max(dim=1).values.sum().cpu())
        top = sorted(scores.items(),key=lambda x: x[1],reverse=True)[:k]
        run[qid] = {docids[di]: float(sc) for di,sc in top}
    return run

def retrieve_hybrid(q_dense, d_dense, q_sparse, d_sparse, q_colbert, d_colbert,
                    docids, qids, k=100, w_dense=0.4, w_sparse=0.2, w_colbert=0.4,
                    cand_k=1000):
    run_d=retrieve_dense(q_dense,d_dense,docids,qids,k=cand_k)
    run_s=retrieve_sparse(q_sparse, d_sparse, docids, qids, k=cand_k)

    did2idx={}
    for i in range(len(docids)):
        did2idx[docids[i]] = i
    candidates={}
    for qid in qids:
        dids = set(run_d.get(qid,{}).keys()) | set(run_s.get(qid,{}).keys())
        candidates[qid] = [did2idx[did] for did in dids]
    run_c=retrieve_colbert(q_colbert, d_colbert, docids, qids, k=cand_k,
                             candidates=candidates)

    run={}
    for qid in qids:
        combined=defaultdict(float)
        for src_run,w in [(run_d,w_dense),(run_s,w_sparse),(run_c,w_colbert)]:
            r=src_run.get(qid, {})
            if not r:
                continue
            vals=list(r.values())
            mn,mx = min(vals),max(vals)
            rng = mx-mn if mx > mn else 1.0
            for did,sc in r.items():
                combined[did] += w*(sc-mn)/rng
        top=sorted(combined.items(), key=lambda x: x[1], reverse=True)[:k]
        run[qid] = dict(top)
    return run

VOCAB = 250002  #xlm-r

def dicts_to_csr(weights):
    from scipy.sparse import csr_matrix
    rows, cols, vals = [], [], []
    for i,d in enumerate(weights):
        for tok, w in d.items():
            rows.append(i)
            cols.append(int(tok))
            vals.append(float(w))
    return csr_matrix((vals, (rows, cols)), shape=(len(weights), VOCAB), dtype=np.float32)

def csr_to_dicts(mat):
    indptr, indices, data = mat.indptr, mat.indices, mat.data
    out=[]
    for i in range(mat.shape[0]):
        d = {}
        for j in range(indptr[i], indptr[i+1]):
            d[str(int(indices[j]))] = float(data[j])
        out.append(d)
    return out

def encode_sparse_with_cache(model, texts, bs, cache_path, model_path):
    from scipy.sparse import save_npz,load_npz
    expected={'n': len(texts), 'model_path': model_path}
    if cache_path is not None and cache_path.exists():
        meta_path=cache_path.with_suffix('.meta.json')
        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
            if all(meta.get(k) == v for k,v in expected.items()):
                print(f'reusing cached sparse ({len(texts)} from {cache_path.name})')
                return csr_to_dicts(load_npz(cache_path))
            else:
                stale = {k: (meta.get(k), v) for k,v in expected.items() if meta.get(k) != v}
                print(f'cache stale ({list(stale)}), re-encoding')
    out=model.encode(texts, batch_size=bs, return_dense=False, return_sparse=True, return_colbert_vecs=False)
    weights = out['lexical_weights']
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True,exist_ok=True)
        mat = dicts_to_csr(weights)
        save_npz(cache_path,mat)
        meta={**expected, 'nnz': int(mat.nnz), 'vocab': VOCAB}
        cache_path.with_suffix('.meta.json').write_text(json.dumps(meta))
    return weights

def encode_dense_with_cache(model,texts,bs,cache_path,model_path):
    expected_meta={'n': len(texts), 'model_path': model_path}
    if cache_path is not None and cache_path.exists():
        meta_path = cache_path.with_suffix('.meta.json')
        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
            if all(meta.get(k) == v for k,v in expected_meta.items()):
                print(f'reusing cached dense ({len(texts)} from {cache_path.name})')
                return np.load(cache_path)
            else:
                stale = {k: (meta.get(k), v) for k,v in expected_meta.items() if meta.get(k) != v}
                print(f'cache stale ({list(stale)}), re-encoding')
    out = model.encode(texts, batch_size=bs, return_dense=True,
                       return_sparse=False, return_colbert_vecs=False)
    embs = np.array(out['dense_vecs'], dtype=np.float32)
    embs=embs / np.linalg.norm(embs, axis=1, keepdims=True)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path,embs)
        meta = {**expected_meta, 'dim': int(embs.shape[1])}
        cache_path.with_suffix('.meta.json').write_text(json.dumps(meta))
    return embs

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model', default='models/base/bge-m3')
    p.add_argument('--mode', default='dense', choices=['dense','sparse','colbert','hybrid'])
    p.add_argument('--benchmark', default='miracl',
                   choices=['miracl','tydi'])
    p.add_argument('--batch_size', type=int, default=64)
    p.add_argument('--k', type=int, default=100)
    args = p.parse_args()

    from src.evaluator import run_to_results, write_result, biencoder_cache, ensure_cache_dirs
    from src.morph import load_or_build_slices
    ensure_cache_dirs()
    name = f'bge_m3_{args.mode}'

    slice_bench = 'miracl' if args.benchmark.startswith('miracl') else 'tydi'
    assigns = load_or_build_slices(slice_bench)

    from FlagEmbedding import BGEM3FlagModel
    print('loading bge-m3')
    model=BGEM3FlagModel(args.model,use_fp16=torch.cuda.is_available())

    if args.benchmark == 'miracl':
        queries,docids,corpus,qrels = load_full()
    else:
        queries,docids,corpus,qrels = load_tydi()
    print(f'{len(queries)} queries, {len(docids)} docs')

    qids=list(queries.keys())
    qtexts = list(queries.values())

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t_total=time.time()

    d_cache_dense  = biencoder_cache / f'bge_m3_dense_{args.benchmark}_docs.npy'
    d_cache_sparse=biencoder_cache / f'bge_m3_sparse_{args.benchmark}_docs.npz'

    if args.mode == 'dense':
        d_embs = encode_dense_with_cache(model, corpus, args.batch_size, d_cache_dense, args.model)
        q_out=model.encode(qtexts, batch_size=args.batch_size, return_dense=True,
                             return_sparse=False, return_colbert_vecs=False)
        q_embs=np.array(q_out['dense_vecs'], dtype=np.float32)
        q_embs = q_embs / np.linalg.norm(q_embs,axis=1,keepdims=True)
        t_ret = time.time()
        run = retrieve_dense(q_embs,d_embs,docids,qids,k=args.k)
    elif args.mode == 'sparse':
        d_sparse=encode_sparse_with_cache(model,corpus,args.batch_size,d_cache_sparse,args.model)
        q_out = model.encode(qtexts,batch_size=args.batch_size,return_dense=False,
                             return_sparse=True,return_colbert_vecs=False)
        t_ret=time.time()
        run = retrieve_sparse(q_out['lexical_weights'], d_sparse, docids, qids, k=args.k)
    else:
        #colbert/hybrid not in active panel
        need_dense = True
        need_sparse = args.mode == 'hybrid'
        need_colbert=True
        d_out = model.encode(corpus,batch_size=args.batch_size,return_dense=need_dense,
                             return_sparse=need_sparse, return_colbert_vecs=need_colbert)
        q_out=model.encode(qtexts,batch_size=args.batch_size,return_dense=need_dense,
                             return_sparse=need_sparse,return_colbert_vecs=need_colbert)
        t_ret = time.time()
        if args.mode == 'colbert':
            d_dense=np.array(d_out['dense_vecs'])
            q_dense=np.array(q_out['dense_vecs'])
            d_dense=d_dense / np.linalg.norm(d_dense, axis=1, keepdims=True)
            q_dense=q_dense / np.linalg.norm(q_dense,axis=1,keepdims=True)
            cands = dense_topk(q_dense, d_dense, qids, topk=1000)
            run = retrieve_colbert(q_out['colbert_vecs'], d_out['colbert_vecs'], docids, qids, k=args.k, candidates=cands)
        else:
            d_dense=np.array(d_out['dense_vecs'])
            q_dense=np.array(q_out['dense_vecs'])
            d_dense=d_dense / np.linalg.norm(d_dense,axis=1,keepdims=True)
            q_dense = q_dense / np.linalg.norm(q_dense,axis=1,keepdims=True)
            run = retrieve_hybrid(q_dense, d_dense,
                                  q_out['lexical_weights'], d_out['lexical_weights'],
                                  q_out['colbert_vecs'], d_out['colbert_vecs'],
                                  docids,qids,k=args.k)

    latency=(time.time()-t_ret) / max(len(queries),1) * 1000
    vram=peak_vram_mb()

    results=run_to_results(run, qrels, assigns, do_bootstrap=True)
    results['overall']['peak_vram_mb']=vram
    results['overall']['latency_ms_per_query'] = round(latency, 1)
    results['overall']['time_s']=int(time.time()-t_total)

    record={
        'model': name,
        'benchmark': args.benchmark,
        'arch': 'bge_m3',
        'model_path': args.model,
        'config': {'mode': args.mode, 'batch_size': args.batch_size, 'k': args.k},
        'n_queries': len(queries),
        'corpus_size': len(docids),
        **results,
    }
    outf = write_result(record, name, args.benchmark)

    ov = results['overall']; sl = results['slices']
    print(f'\n{name} on {args.benchmark}: ndcg@10={ov["ndcg@10"]:.2f}  mrr={ov["mrr"]:.2f}  success@1={ov["success@1"]:.2f}')
    print(f'h-l gap: {sl["hl_gap"]["gap"]:+.2f}')
    print(f'saved {outf}')

if __name__ == '__main__':
    main()
