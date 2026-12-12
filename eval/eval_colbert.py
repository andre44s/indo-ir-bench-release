import sys,json,time,argparse,functools
import torch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.data import load_small,load_tydi,load_full
from src.metrics import metrics,bootstrap_ci
from src.encode import pad_and_stack,retrieve_bf,encode_to_disk,load_disk_cache,retrieve_bf_disk,clear_disk_cache
from src.efficiency import peak_vram_mb

print = functools.partial(print, flush=True)
torch.backends.cudnn.benchmark = True

root = Path(__file__).resolve().parent.parent

def bench_bf(model, queries, docids, corpus, qrels, bs=128, k=100,
             do_bootstrap=False):
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    d_embs = model.encode(corpus, is_query=False, batch_size=bs)
    q_embs = model.encode(list(queries.values()), is_query=True, batch_size=bs)

    vram = peak_vram_mb()

    d_t = pad_and_stack(d_embs)
    q_t = pad_and_stack(q_embs)
    t_ret=time.time()
    run = retrieve_bf(q_t, d_t, docids, list(queries.keys()), k=k)
    latency = (time.time()-t_ret) / max(len(queries),1) * 1000
    ndcg,mrr,r1 = metrics(run, qrels)

    res = {'corpus_size': len(docids), 'n_queries': len(queries),
           'ndcg@10': ndcg, 'mrr': mrr, 'success@1': r1,
           'peak_vram_mb': vram, 'latency_ms_per_query': round(latency,1)}
    if do_bootstrap:
        res['bootstrap'] = bootstrap_ci(run, qrels)
    return res

def bench_disk(model, name, queries, docids, corpus, qrels, bs=128, k=100,
               do_bootstrap=False, model_path=''):
    cache_dir = root / 'eval' / 'cache' / 'colbert'
    cache_dir.mkdir(parents=True,exist_ok=True)
    prefix=str(cache_dir / name)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    emb_mm,lens,meta = load_disk_cache(prefix)
    cache_ok = (emb_mm is not None and meta['n_docs']==len(docids)
                and meta.get('model_path','')==model_path)
    if cache_ok:
        print(f'reusing cached embeddings ({meta["n_docs"]} docs)')
    else:
        print(f'encoding {len(corpus)} passages to disk')
        emb_mm,lens = encode_to_disk(model, corpus, prefix, is_query=False, bs=bs,
                                     model_path=model_path)

    q_embs = model.encode(list(queries.values()), is_query=True, batch_size=bs)
    q_t = pad_and_stack(q_embs)

    vram = peak_vram_mb()

    qids = list(queries.keys())
    t_ret=time.time()
    run = retrieve_bf_disk(q_t, emb_mm, lens, docids, qids, k=k)
    latency = (time.time()-t_ret) / max(len(queries),1) * 1000
    ndcg,mrr,r1 = metrics(run, qrels)

    res = {'corpus_size': len(docids), 'n_queries': len(queries),
           'ndcg@10': ndcg, 'mrr': mrr, 'success@1': r1,
           'peak_vram_mb': vram, 'latency_ms_per_query': round(latency,1)}
    if do_bootstrap:
        res['bootstrap'] = bootstrap_ci(run, qrels)
    return res

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model',required=True)
    p.add_argument('--name',default=None)
    p.add_argument('--benchmark',default='miracl',
                   choices=['miracl','tydi'])
    p.add_argument('--batch_size',type=int,default=128)
    p.add_argument('--k',type=int,default=100)
    p.add_argument('--no_bootstrap',action='store_true')
    p.add_argument('--xmod_language', default=None)
    args=p.parse_args()

    from src.evaluator import run_to_results, write_result, colbert_cache, ensure_cache_dirs
    from src.morph import load_or_build_slices
    ensure_cache_dirs()

    if args.name is None:
        args.name = Path(args.model).name

    slice_bench = 'miracl' if args.benchmark.startswith('miracl') else 'tydi'
    assigns = load_or_build_slices(slice_bench)

    print(f'model: {args.model}')
    if torch.cuda.is_available():
        print(f'gpu: {torch.cuda.get_device_name(0)}')

    from src.model import load_colbert
    print('loading model')
    model = load_colbert(args.model)

    if args.xmod_language:
        #xmod adapter switch, pylate doesnt expose it
        model[0].auto_model.set_default_language(args.xmod_language)
        print(f'xmod lang {args.xmod_language}')

    if args.benchmark == 'miracl':
        queries,docids,corpus,qrels = load_full()
    else:
        queries,docids,corpus,qrels = load_tydi()
    print(f'{len(queries)} queries, {len(docids)} docs')

    qids = list(queries.keys())
    t_total = time.time()

    cache_key = args.name if args.benchmark == 'miracl' else args.name + '_tydi'
    prefix = str(colbert_cache / cache_key)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    emb_mm, lens, meta = load_disk_cache(prefix)
    cache_ok = (emb_mm is not None and meta['n_docs']==len(docids)
                and meta.get('model_path','')==args.model)
    if cache_ok:
        print(f'reusing cached embeddings ({meta["n_docs"]} docs)')
    else:
        print(f'encoding {len(corpus)} passages to disk')
        emb_mm, lens = encode_to_disk(model, corpus, prefix, is_query=False,
                                      bs=args.batch_size, model_path=args.model)
    q_embs = model.encode(list(queries.values()), is_query=True, batch_size=args.batch_size)
    vram = peak_vram_mb()
    q_t = pad_and_stack(q_embs)
    t_ret = time.time()
    run = retrieve_bf_disk(q_t, emb_mm, lens, docids, qids, k=args.k)

    latency = (time.time()-t_ret) / max(len(queries),1) * 1000
    results = run_to_results(run, qrels, assigns, do_bootstrap=not args.no_bootstrap)
    results['overall']['peak_vram_mb'] = vram
    results['overall']['latency_ms_per_query'] = round(latency, 1)
    results['overall']['time_s'] = int(time.time()-t_total)

    record = {
        'model': args.name,
        'benchmark': args.benchmark,
        'arch': 'colbert',
        'model_path': args.model,
        'config': {'batch_size': args.batch_size, 'k': args.k,
                   **({'xmod_language': args.xmod_language} if args.xmod_language else {})},
        'n_queries': len(queries),
        'corpus_size': len(docids),
        **results,
    }
    outf = write_result(record, args.name, args.benchmark)

    ov = results['overall']; sl = results['slices']
    print(f'\n{args.name} on {args.benchmark}: ndcg@10={ov["ndcg@10"]:.2f}  mrr={ov["mrr"]:.2f}  success@1={ov["success@1"]:.2f}')
    print(f'h-l gap: {sl["hl_gap"]["gap"]:+.2f}')
    print(f'saved {outf}')

if __name__ == '__main__':
    main()
