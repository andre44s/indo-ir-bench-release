import sys,json,argparse,subprocess
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

root = Path(__file__).resolve().parent.parent
results_dir = root / 'eval' / 'results'
py = str(root / 'env' / 'bin' / 'python')

models = {
    'bm25': {'arch': 'bm25', 'args': []},
    'bm25_nostem': {'arch': 'bm25', 'args': ['--no_stem']},
    'lazarus_e5_small': {'arch': 'biencoder', 'args': ['--model','models/base/lazarus-e5-small','--name','lazarus_e5_small']},
    'mcontriever': {'arch': 'biencoder', 'args': ['--model','models/base/mcontriever','--name','mcontriever','--no_normalize']},
    'me5_large': {'arch': 'biencoder', 'args': ['--model','models/base/me5-large','--name','me5_large','--query_prefix','query: ','--doc_prefix','passage: ']},
    'lazarus_nusabert_large': {'arch': 'biencoder', 'args': ['--model','models/base/lazarus-nusabert-large','--name','lazarus_nusabert_large']},
    'bge_m3_dense': {'arch': 'bge_m3', 'args': ['--mode','dense']},
    'bge_m3_sparse': {'arch': 'bge_m3', 'args': ['--mode','sparse']},
    'jina_colbert_v2': {'arch': 'colbert', 'args': ['--model','models/base/jina-colbert-v2','--name','jina_colbert_v2']},
    'colbert_xm': {'arch': 'colbert', 'args': ['--model','models/base/colbert-xm','--name','colbert_xm','--xmod_language','id_ID']},
    'openai_te3_large': {'arch': 'proprietary', 'args': ['--provider','openai','--model','text-embedding-3-large','--name','openai_te3_large']},
    'openai_te3_small': {'arch': 'proprietary', 'args': ['--provider','openai','--model','text-embedding-3-small','--name','openai_te3_small']},
    'voyage_3_large':   {'arch': 'proprietary', 'args': ['--provider','voyage','--model','voyage-3-large','--name','voyage_3_large']},
    'cohere_embed_v4':  {'arch': 'proprietary', 'args': ['--provider','cohere','--model','embed-v4.0','--name','cohere_embed_v4']},
}
benchmarks = ['miracl','tydi']

arch_script = {
    'bm25': 'eval/eval_bm25.py',
    'biencoder': 'eval/eval_biencoder.py',
    'bge_m3': 'eval/eval_bge_m3.py',
    'colbert': 'eval/eval_colbert.py',
    'proprietary': 'eval/eval_proprietary.py',
}

def expected_config(reg):
    cfg = {}
    if reg['arch'] == 'bm25':
        cfg['no_stem'] = '--no_stem' in reg['args']
    elif reg['arch'] == 'biencoder':
        a = reg['args']
        cfg['normalize'] = '--no_normalize' not in a
        for flag in ('--query_prefix','--doc_prefix'):
            if flag in a:
                cfg[flag.lstrip('-')] = a[a.index(flag)+1]
    elif reg['arch'] == 'bge_m3':
        a = reg['args']
        cfg['mode'] = a[a.index('--mode')+1] if '--mode' in a else 'dense'
    elif reg['arch'] == 'colbert':
        a = reg['args']
        if '--xmod_language' in a:
            cfg['xmod_language'] = a[a.index('--xmod_language')+1]
    elif reg['arch'] == 'proprietary':
        a = reg['args']
        cfg['provider'] = a[a.index('--provider')+1]
        cfg['model']    = a[a.index('--model')+1]
    return cfg

def expected_model_path(reg):
    a = reg['args']
    if reg['arch'] == 'proprietary':
        return f'{a[a.index("--provider")+1]}/{a[a.index("--model")+1]}'
    if '--model' in a:
        return a[a.index('--model')+1]
    if reg['arch'] == 'bm25':
        return 'pyserini/bm25'
    if reg['arch'] == 'bge_m3':
        return 'models/base/bge-m3'
    return None

corpus_n = {'miracl': 1446315, 'tydi': 1469399}  #pinned full-corpus sizes, see src/data.py

def output_exists(model, benchmark, reg):
    outf = results_dir / f'{model}_{benchmark}.json'
    if not outf.exists():
        return False
    try:
        d = json.loads(outf.read_text())
    except Exception:
        return False
    if d.get('arch') != reg['arch']:
        return False
    if d.get('corpus_size') != corpus_n.get(benchmark):  #catches stale small-corpus results
        return False
    want_mp = expected_model_path(reg)
    if want_mp is not None and d.get('model_path') != want_mp:
        return False
    expected = expected_config(reg)
    stored = d.get('config', {})
    for k, v in expected.items():
        if stored.get(k) != v:
            return False
    if not d.get('per_query_ndcg10'):
        return False
    return True

def run_one(model, benchmark, force=False, dry_run=False):
    reg = models[model]
    if reg['arch'] == 'proprietary':
        print(f'[refuse] {model} {benchmark}, run eval_proprietary.py with --confirm_cost')
        return 'fail'
    if not force and output_exists(model, benchmark, reg):
        print(f'[skip] {model} {benchmark}')
        return 'skip'
    cmd = [py, arch_script[reg['arch']], '--benchmark', benchmark] + reg['args']
    if dry_run:
        print(f'[would-run] {" ".join(cmd)}')
        return 'would_run'
    print(f'[run]  {" ".join(cmd)}')
    r = subprocess.run(cmd)
    return 'ok' if r.returncode == 0 else 'fail'

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--models', default='all')
    p.add_argument('--benchmarks', default='all')
    p.add_argument('--force', action='store_true')
    p.add_argument('--dry-run', action='store_true', dest='dry_run')
    p.add_argument('--skip-fertility', action='store_true', dest='skip_fertility')
    args = p.parse_args()

    if args.models == 'all':
        #skip proprietary by default
        sel_models = [m for m,r in models.items() if r['arch'] != 'proprietary']
    else:
        sel_models = args.models.split(',')
    sel_benches = benchmarks if args.benchmarks == 'all' else args.benchmarks.split(',')

    n = {'ok': 0, 'skip': 0, 'fail': 0, 'would_run': 0}
    for m in sel_models:
        if m not in models:
            print(f'unknown model: {m}')
            continue
        for b in sel_benches:
            n[run_one(m, b, args.force, args.dry_run)] += 1
    if args.dry_run:
        print(f'\ndry-run summary: {n["would_run"]} would run, {n["skip"]} skip')
    else:
        print(f'\nsummary: {n["ok"]} ok, {n["skip"]} skip, {n["fail"]} fail')

    #fertility analysis as final step, cpu only, ~5 min
    fert_out = results_dir / 'fertility.json'
    if args.skip_fertility:
        print('skipping fertility (--skip-fertility)')
    elif fert_out.exists() and not args.force:
        print(f'fertility.json already exists, skipping (use --force to recompute)')
    elif args.dry_run:
        print(f'[would-run] {py} eval/fertility_analysis.py')
    else:
        print('\nrunning fertility analysis')
        subprocess.run([py, 'eval/fertility_analysis.py'])

    if n['fail'] > 0:
        sys.exit(1)

if __name__ == '__main__':
    main()
