import sys,json,argparse,functools,random,re,string
import numpy as np
from pathlib import Path
from collections import defaultdict

sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from src.data import load_full, rev_miracl, hf_cache
from src.morph import load_or_build_slices
from datasets import load_dataset
from transformers import AutoTokenizer

print = functools.partial(print, flush=True)

root = Path(__file__).resolve().parent.parent

tokenizers = {
    'jina_colbert_v2': 'models/base/jina-colbert-v2',
    'bge_m3': 'models/base/bge-m3',
    'me5_large': 'models/base/me5-large',
    'lazarus_e5_small': 'models/base/lazarus-e5-small',
    'lazarus_nusabert_large': 'models/base/lazarus-nusabert-large',
    'mcontriever': 'models/base/mcontriever',
    'colbert_xm': 'models/base/colbert-xm',
}

_word_strip=str.maketrans('', '', string.punctuation.replace('-','').replace("'",''))

def count_words(text):
    cleaned = text.translate(_word_strip)
    tokens = cleaned.split()
    return [t for t in tokens if t.strip()]

def fertility(tokenizer, texts):
    total_subwords = 0
    total_words = 0
    for t in texts:
        total_words += len(count_words(t))
        ids = tokenizer.encode(t,add_special_tokens=False)
        total_subwords += len(ids)
    if total_words == 0:
        return None,0,0
    return total_subwords / total_words, total_subwords, total_words

#bootstrap CI on the HIGH-LOW slice fertility gap (tab:fertility); query list order matters for the draws
FAMILIES = {'xlm-roberta': 'models/base/bge-m3',
            'nusabert': 'models/base/lazarus-nusabert-large',
            'mbert': 'models/base/mcontriever'}

def fertility_ci():
    assigns = load_or_build_slices('miracl')
    ds = load_dataset('miracl/miracl', 'id', split='dev', trust_remote_code=True,
                      revision=rev_miracl, cache_dir=hf_cache)
    q = {r['query_id']: r['query'] for r in ds}
    lo_q = [q[i] for i in assigns if assigns[i] == 'LOW' and i in q]
    hi_q = [q[i] for i in assigns if assigns[i] == 'HIGH' and i in q]

    out = {'method': 'query-level bootstrap of HIGH-LOW slice fertility (subwords/word), 2000 resamples, seed 42',
           'families': {}}
    for fam, path in FAMILIES.items():
        tok = AutoTokenizer.from_pretrained(str(root / path), trust_remote_code=True)
        def counts(texts):
            return np.array([(len(tok.encode(t, add_special_tokens=False)), len(count_words(t))) for t in texts], dtype=float)
        lo, hi = counts(lo_q), counts(hi_q)
        def fert(c):  # ratio of sums = subwords/words
            return c[:, 0].sum() / c[:, 1].sum()
        point = fert(hi) - fert(lo)
        rng = np.random.RandomState(42)
        boot = np.empty(2000)
        for b in range(2000):
            li = rng.randint(0, len(lo), len(lo)); hialt = rng.randint(0, len(hi), len(hi))
            boot[b] = fert(hi[hialt]) - fert(lo[li])
        cl, ch = np.percentile(boot, [2.5, 97.5])
        out['families'][fam] = {'high_minus_low': round(float(point), 3),
                                'ci95': [round(float(cl), 3), round(float(ch), 3)],
                                'includes_zero': bool(cl <= 0 <= ch)}
        print(f"  {fam:12s} HIGH-LOW = {point:+.3f}  95% CI [{cl:+.3f}, {ch:+.3f}]  "
              f"{'includes 0 (supports flat)' if cl <= 0 <= ch else 'excludes 0'}")
    return out

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--n_passages', type=int, default=10000)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--force', action='store_true')
    args = p.parse_args()

    outf = root / 'eval' / 'results' / 'fertility.json'
    if outf.exists() and not args.force:
        print(f'fertility.json already exists, use --force to recompute')
        cur = json.load(open(outf))
        if 'hl_gap_ci' not in cur:  # upgrade old artifact in place
            cur['hl_gap_ci'] = fertility_ci()
            outf.write_text(json.dumps(cur, indent=2))
        print(json.dumps(cur, indent=2))
        return

    print(f'fertility analysis, seed={args.seed}, n_passages={args.n_passages}')

    print('loading miracl-id corpus')
    queries,docids,corpus,qrels = load_full()
    rng = random.Random(args.seed)
    sample_idx=rng.sample(range(len(corpus)),min(args.n_passages,len(corpus)))
    sample_passages=[corpus[i] for i in sample_idx]
    print(f'sampled {len(sample_passages)} passages')

    assigns=load_or_build_slices('miracl')
    qids_by_slice = {'LOW': [], 'MED': [], 'HIGH': []}
    for qid, sl in assigns.items():
        if qid in queries and sl in qids_by_slice:
            qids_by_slice[sl].append(qid)
    slice_texts={sl: [queries[qid] for qid in qs] for sl,qs in qids_by_slice.items()}
    for sl,txts in slice_texts.items():
        print(f'  slice {sl}: {len(txts)} queries')

    from transformers import AutoTokenizer
    results = {}
    for name, model_path in tokenizers.items():
        print(f'\n{name} ({model_path})')
        try:
            tok=AutoTokenizer.from_pretrained(model_path,trust_remote_code=True)
        except Exception as e:
            print(f'  failed to load tokenizer: {e}')
            results[name]={'error': str(e)}
            continue

        overall_f, overall_subs, overall_words = fertility(tok, sample_passages)
        print(f'  overall: {overall_f:.3f} ({overall_subs} subwords / {overall_words} words)')

        by_slice = {}
        for sl in ('LOW','MED','HIGH'):
            f_sl, subs_sl, wds_sl = fertility(tok, slice_texts[sl])
            by_slice[sl] = {'fertility': round(f_sl,3) if f_sl else None,
                            'n_subwords': subs_sl, 'n_words': wds_sl,
                            'n_queries': len(slice_texts[sl])}
            print(f'  {sl}: {f_sl:.3f}')

        results[name] = {
            'tokenizer_path': model_path,
            'overall_fertility': round(overall_f, 3),
            'overall_n_subwords': overall_subs,
            'overall_n_words': overall_words,
            'overall_n_passages': len(sample_passages),
            'by_slice': by_slice,
        }

    out={
        'method': 'subword fertility = total subwords / total words (rust et al. 2021)',
        'sample_size': len(sample_passages),
        'corpus': 'miracl-id full (revision pinned in src/data.py)',
        'seed': args.seed,
        'word_definition': 'whitespace split, punctuation stripped, hyphen preserved (reduplication = 1 word), clitics attached',
        'note': 'commercial api models (cohere, openai) excluded, no tokenizer access',
        'models': results,
    }
    print('\nbootstrap CI on HIGH-LOW fertility:')
    out['hl_gap_ci'] = fertility_ci()
    outf.parent.mkdir(parents=True, exist_ok=True)
    with open(outf, 'w') as f:
        json.dump(out, f, indent=2)
    print(f'\nsaved {outf}')

    print('\nper-model fertility table:')
    print(f'{"model":<28} {"overall":>8} {"LOW":>7} {"MED":>7} {"HIGH":>7}')
    print('-'*70)
    for name,r in results.items():
        if 'error' in r:
            continue
        bs = r['by_slice']
        print(f'{name:<28} {r["overall_fertility"]:>8.3f} {bs["LOW"]["fertility"]:>7.3f} {bs["MED"]["fertility"]:>7.3f} {bs["HIGH"]["fertility"]:>7.3f}')

if __name__ == '__main__':
    main()
