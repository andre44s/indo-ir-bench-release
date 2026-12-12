import sys,json,time,argparse,functools
import numpy as np
import torch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.data import load_small,load_full,load_tydi
from src.morph import load_or_build_slices
from src.evaluator import run_to_results, write_result, biencoder_cache, ensure_cache_dirs
from src.efficiency import peak_vram_mb

print = functools.partial(print, flush=True)

def encode_with_cache(model, texts, bs, cache_path, model_path, normalize=True, query_prefix='', doc_prefix=''):
    expected_meta = {
        'n': len(texts),
        'model_path': model_path,
        'normalize': normalize,
        'query_prefix': query_prefix,
        'doc_prefix': doc_prefix,
    }
    if cache_path is not None and cache_path.exists():
        meta_path = cache_path.with_suffix('.meta.json')
        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
            if all(meta.get(k) == v for k,v in expected_meta.items()):
                print(f'reusing cached embeddings ({len(texts)} from {cache_path.name})')
                return np.load(cache_path)
            else:
                stale = {k: (meta.get(k), v) for k,v in expected_meta.items() if meta.get(k) != v}
                print(f'cache stale ({list(stale)}), re-encoding')
    embs = model.encode(texts, batch_size=bs, normalize_embeddings=normalize, show_progress_bar=True)
    embs = np.asarray(embs, dtype=np.float32)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, embs)
        meta = {**expected_meta, 'dim': int(embs.shape[1])}
        cache_path.with_suffix('.meta.json').write_text(json.dumps(meta))
    return embs

def retrieve_cosine(q_embs, d_embs, docids, qids, k=100):
    run={}
    chunk = 64
    for i in range(0, len(qids), chunk):
        q = q_embs[i:i+chunk]
        scores = q @ d_embs.T
        idx = np.argsort(-scores, axis=1)[:, :k]
        for j in range(len(q)):
            top = idx[j]
            run[qids[i+j]] = {docids[t]: float(scores[j, t]) for t in top}
    return run

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--name', default=None)
    p.add_argument('--benchmark', default='miracl',
                   choices=['miracl','tydi'])
    p.add_argument('--batch_size', type=int, default=64)
    p.add_argument('--query_prefix', default='')
    p.add_argument('--doc_prefix', default='')
    p.add_argument('--no_normalize', action='store_true')
    p.add_argument('--k', type=int, default=100)
    args = p.parse_args()

    ensure_cache_dirs()
    if args.name is None:
        args.name = Path(args.model).name
    normalize = not args.no_normalize

    slice_bench = 'miracl' if args.benchmark.startswith('miracl') else 'tydi'
    assigns = load_or_build_slices(slice_bench)

    from sentence_transformers import SentenceTransformer
    print('loading model')
    model = SentenceTransformer(args.model, trust_remote_code=True)

    if args.benchmark == 'miracl':
        queries,docids,corpus,qrels = load_full()
    else:
        queries,docids,corpus,qrels = load_tydi()
    print(f'{len(queries)} queries, {len(docids)} docs')

    dtexts = [args.doc_prefix + d for d in corpus] if args.doc_prefix else corpus
    qtexts = [args.query_prefix + q for q in queries.values()] if args.query_prefix else list(queries.values())

    d_cache = biencoder_cache / f'{args.name}_{args.benchmark}_docs.npy'

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t_total = time.time()
    print(f'encoding docs (normalize={normalize})')
    d_embs = encode_with_cache(model, dtexts, args.batch_size, d_cache,
                               model_path=args.model, normalize=normalize,
                               query_prefix=args.query_prefix, doc_prefix=args.doc_prefix)
    print('encoding queries')
    q_embs = model.encode(qtexts, batch_size=args.batch_size,
                          normalize_embeddings=normalize, show_progress_bar=False)
    q_embs = np.asarray(q_embs, dtype=np.float32)

    vram = peak_vram_mb()
    t_ret = time.time()
    run = retrieve_cosine(q_embs, d_embs, docids, list(queries.keys()), k=args.k)
    latency = (time.time()-t_ret) / max(len(queries),1) * 1000

    results = run_to_results(run, qrels, assigns, do_bootstrap=True)
    results['overall']['peak_vram_mb'] = vram
    results['overall']['latency_ms_per_query'] = round(latency, 1)
    results['overall']['time_s'] = int(time.time()-t_total)

    record = {
        'model': args.name,
        'benchmark': args.benchmark,
        'arch': 'biencoder',
        'model_path': args.model,
        'config': {'normalize': normalize, 'batch_size': args.batch_size,
                   'query_prefix': args.query_prefix, 'doc_prefix': args.doc_prefix, 'k': args.k},
        'n_queries': len(queries),
        'corpus_size': len(docids),
        **results,
    }
    outf = write_result(record, args.name, args.benchmark)

    ov = results['overall']
    sl = results['slices']
    print(f'\n{args.name} on {args.benchmark}: ndcg@10={ov["ndcg@10"]:.2f}  mrr={ov["mrr"]:.2f}  success@1={ov["success@1"]:.2f}')
    print(f'h-l gap: {sl["hl_gap"]["gap"]:+.2f}  [{sl["hl_gap"]["ci95"][0]:.2f}, {sl["hl_gap"]["ci95"][1]:.2f}]{"*" if sl["hl_gap"]["significant"] else ""}')
    print(f'saved {outf}')

if __name__ == '__main__':
    main()
