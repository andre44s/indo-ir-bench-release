import json,sys,time,argparse,functools,subprocess,tempfile,os,shutil
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.data import load_small,load_tydi,load_full
from src.efficiency import dir_size_mb

print = functools.partial(print, flush=True)

root = Path(__file__).resolve().parent.parent

def ensure_index(name, docids, corpus, lang='id'):
    idx_dir = root / 'eval' / 'cache' / 'bm25' / name
    if idx_dir.exists() and len(list(idx_dir.glob('*'))) > 5:
        from pyserini.search.lucene import LuceneSearcher
        n = LuceneSearcher(str(idx_dir)).num_docs
        if n == len(docids):
            return idx_dir
        print(f'cached index {name} has {n} docs, expected {len(docids)}, rebuilding')
        shutil.rmtree(idx_dir)

    n_threads = os.cpu_count() or 4
    n_shards = min(n_threads, max(1, len(docids) // 1000))  #at least 1 shard, cap by thread count

    print(f'building lucene index for {len(docids)} docs, {n_shards} shards, {n_threads} threads')
    with tempfile.TemporaryDirectory() as tmp:
        shard_files = []
        for i in range(n_shards):
            shard_files.append(open(Path(tmp) / f'docs_{i:02d}.jsonl', 'w', encoding='utf-8'))
        for i in range(len(docids)):
            row = json.dumps({'id':docids[i],'contents':corpus[i]},ensure_ascii=False)
            shard_files[i % n_shards].write(row + '\n')
        for f in shard_files:
            f.close()

        idx_dir.mkdir(parents=True,exist_ok=True)
        cmd = [
            sys.executable,'-m','pyserini.index.lucene',
            '--collection','JsonCollection',
            '--input',tmp,
            '--index',str(idx_dir),
            '--generator','DefaultLuceneDocumentGenerator',
            '--threads',str(n_threads),
            '--storePositions','--storeDocvectors','--storeRaw',
        ]
        if lang:
            cmd += ['--language',lang]
        subprocess.run(cmd,check=True)
    return idx_dir

def search_bm25(idx_dir, queries, k=100, lang='id'):
    from pyserini.search.lucene import LuceneSearcher
    searcher = LuceneSearcher(str(idx_dir))
    if lang:
        searcher.set_language(lang)

    n_threads = os.cpu_count() or 4
    qids = list(queries.keys())
    qtexts = [queries[qid] for qid in qids]
    qid_strs = [str(q) for q in qids]
    print(f'bm25 batch search ({len(qids)} queries, {n_threads} threads)')
    hits_map = searcher.batch_search(qtexts, qid_strs, k=k, threads=n_threads)

    run={}
    for qid in qids:
        hits = hits_map.get(str(qid), [])
        run[qid] = {h.docid: h.score for h in hits}
    return run

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--benchmark',default='miracl',
                   choices=['miracl','tydi'])
    p.add_argument('--no_stem',action='store_true')
    p.add_argument('--k',type=int,default=100)
    args=p.parse_args()

    from src.evaluator import run_to_results, write_result, ensure_cache_dirs
    from src.morph import load_or_build_slices
    ensure_cache_dirs()

    #no_stem drops the indonesian analyzer; lucene default leaves indonesian forms unstemmed
    #but still english-stems rare code-mixed tokens, so not a pure whitespace baseline
    lang = None if args.no_stem else 'id'
    name = 'bm25_nostem' if args.no_stem else 'bm25'

    if args.benchmark == 'miracl':
        queries,docids,corpus,qrels = load_full()
        idx_base = 'bm25_miracl'
    else:
        queries,docids,corpus,qrels = load_tydi()
        idx_base = 'bm25_tydi'
    idx_name = idx_base + ('_nostem' if args.no_stem else '')

    slice_bench = 'miracl' if args.benchmark.startswith('miracl') else 'tydi'
    assigns = load_or_build_slices(slice_bench)

    print(f'{len(queries)} queries, {len(docids)} docs')
    t_total = time.time()
    idx_dir = ensure_index(idx_name, docids, corpus, lang=lang)

    t_ret = time.time()
    run = search_bm25(idx_dir, queries, k=args.k, lang=lang)
    latency = (time.time()-t_ret) / max(len(queries),1) * 1000

    results = run_to_results(run, qrels, assigns, do_bootstrap=True)
    results['overall']['latency_ms_per_query'] = round(latency, 1)
    results['overall']['peak_vram_mb'] = 0.0
    results['overall']['time_s'] = int(time.time()-t_total)
    results['overall']['index_size_mb'] = dir_size_mb(idx_dir)

    record = {
        'model': name,
        'benchmark': args.benchmark,
        'arch': 'bm25',
        'model_path': 'pyserini/bm25',
        'config': {'no_stem': args.no_stem, 'k': args.k},
        'n_queries': len(queries),
        'corpus_size': len(docids),
        **results,
    }
    outf = write_result(record, name, args.benchmark)

    ov = results['overall']
    sl = results['slices']
    print(f'\n{name} on {args.benchmark}: ndcg@10={ov["ndcg@10"]:.2f}  mrr={ov["mrr"]:.2f}  success@1={ov["success@1"]:.2f}')
    print(f'h-l gap: {sl["hl_gap"]["gap"]:+.2f}  [{sl["hl_gap"]["ci95"][0]:.2f}, {sl["hl_gap"]["ci95"][1]:.2f}]{"*" if sl["hl_gap"]["significant"] else ""}')
    print(f'saved {outf}')

if __name__ == '__main__':
    main()
