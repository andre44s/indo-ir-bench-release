import json
import sys
from pathlib import Path

root = Path(__file__).resolve().parent.parent
results_dir = root / 'eval' / 'results'

include_models = {'bm25','lazarus_e5_small','lazarus_nusabert_large','me5_large',
                  'mcontriever','bge_m3_dense','bge_m3_sparse','jina_colbert_v2'}

display = {
    'bm25': 'BM25',
    'lazarus_e5_small': 'Lazarus-E5-small',
    'lazarus_nusabert_large': 'Lazarus-NusaBERT-large',
    'me5_large': 'mE5-large',
    'mcontriever': 'mContriever',
    'bge_m3_dense': 'BGE-M3 (dense)',
    'bge_m3_sparse': 'BGE-M3 (sparse)',
    'jina_colbert_v2': 'Jina-ColBERT-v2',
}

rows = []
for jf in sorted(results_dir.glob('*_miracl.json')):
    with open(jf) as f:
        d = json.load(f)
    model_key = d.get('model', jf.stem.replace('_miracl',''))
    if model_key not in include_models:
        continue
    ov = d.get('overall', {})
    if not ov:
        print(f'warn: no overall in {jf.name}', file=sys.stderr)
        continue
    rows.append({
        'model_key': model_key,
        'model': display.get(model_key, model_key),
        'ndcg@10': ov.get('ndcg@10'),
        'mrr': ov.get('mrr'),
        'latency_ms_per_query': ov.get('latency_ms_per_query'),
        'corpus_size': d.get('corpus_size'),
        'n_queries': d.get('n_queries'),
    })

#sort by ndcg desc
rows.sort(key=lambda r: r['ndcg@10'] if r['ndcg@10'] is not None else -1, reverse=True)

header = f"| {'model':<30} | {'ndcg@10':>8} | {'mrr':>8} | {'latency (ms/q)':>15} |"
sep = f"| {'-'*30} | {'-'*8} | {'-'*8} | {'-'*15} |"
print(header)
print(sep)
for r in rows:
    if r['ndcg@10'] == None:
        ndcg = 'n/a'
    else:
        ndcg = f"{r['ndcg@10']:.2f}"
    mrr = f"{r['mrr']:.2f}" if r['mrr'] is not None else 'n/a'
    lat = f"{r['latency_ms_per_query']:.1f}" if r['latency_ms_per_query'] is not None else 'n/a'
    print(f"| {r['model']:<30} | {ndcg:>8} | {mrr:>8} | {lat:>15} |")

out_path = root / 'eval' / 'results' / 'latency_table.json'
out = {
    'description': 'latency and ndcg on miracl-id full corpus dev set',
    'benchmark': 'miracl',
    'models': rows,
}
with open(out_path, 'w', encoding='utf-8') as f:
    json.dump(out, f, indent=2, ensure_ascii=False)
print(f'saved to {out_path}')
