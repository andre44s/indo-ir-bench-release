import json,re,sys,functools
import numpy as np
from pathlib import Path
from collections import defaultdict
from datasets import load_dataset
from src.metrics import metrics
import pytrec_eval

print = functools.partial(print, flush=True)

root = Path(__file__).resolve().parent.parent

#small english stopword set, just to flag code-mixed indonesian-english queries
en_markers = {'the','and','of','to','with','for','in','on','at','from','how','what','when','where','why','who','which','is','are','was','were','be','best','top','vs','about','my','your','our','their'}

def has_reduplication(query):
    #buku-buku, kira-kira, dst. require >=3 char roots to skip false positives
    return bool(re.search(r'\b(\w{3,})-\1\b', query.lower()))

def has_circumfix(query, stemmer):
    #word with prefix and suffix both, ie len(surface) - len(stem) >= 5 and stem is a real substring
    for w in re.findall(r'[a-zA-Z]{6,}', query.lower()):
        s = stemmer(w)
        if len(w) - len(s) >= 5 and s in w and s != w:
            return True
    return False

def has_codemix(query):
    words = re.findall(r'[a-zA-Z]+', query.lower())
    return any(w in en_markers for w in words)

def query_length(query):
    return len(re.findall(r'[a-zA-Z]+', query))

def short_query(query):
    return query_length(query) <= 4

def _stem_fn(stemmer):
    cache = {}
    if stemmer == 'sastrawi':
        from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
        base = StemmerFactory().create_stemmer().stem
    elif stemmer == 'simplemma':
        import simplemma
        base = lambda w: simplemma.lemmatize(w, lang='id', greedy=True)
    else:
        raise ValueError(f'unknown stemmer: {stemmer}')
    def stem(w):
        if w not in cache:
            cache[w] = base(w)
        return cache[w]
    return stem

def _mismatch_ratios(benchmark, stemmer):
    #per-query (mismatch_ratio, n_shared_roots) over the relevant passages
    from src.data import rev_miracl, rev_mrtydi, rev_mrtydi_corpus, hf_cache
    stem = _stem_fn(stemmer)
    if benchmark == 'miracl':
        ds = load_dataset('miracl/miracl', 'id', split='dev', trust_remote_code=True,
                          revision=rev_miracl, cache_dir=hf_cache)
        get_pos = lambda row: [(p.get('title','') + ' ' + p['text']).strip() for p in row['positive_passages']]
    elif benchmark == 'tydi':
        #mr-tydi dev positive_passages only carry docids, text is empty. resolve from the corpus
        ds = load_dataset('castorini/mr-tydi', 'indonesian', split='dev', trust_remote_code=True,
                          revision=rev_mrtydi, cache_dir=hf_cache)
        need = {p['docid'] for row in ds for p in row['positive_passages']}
        corpus = load_dataset('castorini/mr-tydi-corpus', 'indonesian', split='train', trust_remote_code=True,
                              revision=rev_mrtydi_corpus, cache_dir=hf_cache)
        did2text = {r['docid']: (r.get('title','') + ' ' + r['text']).strip() for r in corpus if r['docid'] in need}
        get_pos = lambda row: [did2text.get(p['docid'], '') for p in row['positive_passages']]
    else:
        raise ValueError(f'unknown benchmark: {benchmark}')

    out = {}
    for row in ds:
        qid = row['query_id']
        q_words = re.findall(r'[a-zA-Z]{3,}', row['query'].lower())
        q_root2surf = {stem(w): w for w in q_words}
        pos = get_pos(row)
        if len(pos) == 0:
            continue
        total_shared = n_mm = 0
        for ptext in pos:
            p_root2surfs = defaultdict(set)
            for w in re.findall(r'[a-zA-Z]{3,}', ptext.lower()):
                p_root2surfs[stem(w)].add(w)
            for qr, qs in q_root2surf.items():
                if qr in p_root2surfs:
                    total_shared += 1
                    if qs not in p_root2surfs[qr]:
                        n_mm += 1
        out[qid] = (n_mm / max(total_shared, 1), total_shared)
    return out

def terciles(ratio_by_qid):
    order = sorted(ratio_by_qid, key=lambda q: ratio_by_qid[q])
    n = len(order); lo, hi = n // 3, 2 * n // 3
    return {q: ('LOW' if i < lo else 'MED' if i < hi else 'HIGH') for i, q in enumerate(order)}

def load_or_build_slices(benchmark='miracl', stemmer='sastrawi'):
    cache_name = f'{benchmark}.json' if stemmer == 'sastrawi' else f'{benchmark}_{stemmer}.json'
    slicef = root / 'eval' / 'cache' / 'slices' / cache_name
    if slicef.exists():
        with open(slicef) as f:
            assigns = json.load(f)
        print('loaded {} slice assignments from cache ({})'.format(len(assigns), benchmark))
        return assigns

    print(f'computing morphological slices for {benchmark} ({stemmer})')
    ratios = _mismatch_ratios(benchmark, stemmer)
    assigns = terciles({q: round(r, 3) for q, (r, _) in ratios.items()})  # rounded sort, matches the shipped caches
    slicef.parent.mkdir(parents=True, exist_ok=True)
    with open(slicef, 'w') as f:
        json.dump(assigns, f)
    print('saved {} assignments ({})'.format(len(assigns), benchmark))
    return assigns

#persist the continuous variables behind the LOW/MED/HIGH labels so confound checks run from the artifact
def persist_features(benchmark='miracl'):
    from src.data import rev_miracl, rev_mrtydi, rev_mrtydi_corpus, hf_cache
    stem = _stem_fn('sastrawi')

    if benchmark == 'miracl':
        ds = load_dataset('miracl/miracl', 'id', split='dev', trust_remote_code=True,
                          revision=rev_miracl, cache_dir=hf_cache)
        get_pos = lambda row: [(p.get('title','') + ' ' + p['text']).strip() for p in row['positive_passages']]
    else:
        ds = load_dataset('castorini/mr-tydi', 'indonesian', split='dev', trust_remote_code=True,
                          revision=rev_mrtydi, cache_dir=hf_cache)
        need = {p['docid'] for row in ds for p in row['positive_passages']}
        corpus = load_dataset('castorini/mr-tydi-corpus', 'indonesian', split='train', trust_remote_code=True,
                              revision=rev_mrtydi_corpus, cache_dir=hf_cache)
        did2text = {r['docid']: (r.get('title','') + ' ' + r['text']).strip() for r in corpus if r['docid'] in need}
        get_pos = lambda row: [did2text.get(p['docid'], '') for p in row['positive_passages']]

    feat = {}
    for row in ds:
        qid = row['query_id']
        q_words = re.findall(r'[a-zA-Z]{3,}', row['query'].lower())
        q_pairs = [(w, stem(w)) for w in q_words]
        pos = [t for t in get_pos(row) if t]
        if not pos:
            continue
        n_aff = sum(1 for s, r in q_pairs if s != r)
        aff = n_aff / max(len(q_pairs), 1)
        q_root2surf = {r: s for s, r in q_pairs}
        total_shared = n_mm = 0
        for ptext in pos:
            p_root2surfs = defaultdict(set)
            for w in re.findall(r'[a-zA-Z]{3,}', ptext.lower()):
                p_root2surfs[stem(w)].add(w)
            for qr, qs in q_root2surf.items():
                if qr in p_root2surfs:
                    total_shared += 1
                    if qs not in p_root2surfs[qr]:
                        n_mm += 1
        feat[qid] = {'mismatch_ratio': round(n_mm / max(total_shared, 1), 3),
                     'affix_density': round(aff, 3),
                     'n_query_terms': len(q_pairs),
                     'total_shared_roots': total_shared,
                     'n_rel_passages': len(pos),
                     'gold_len_words': sum(len(re.findall(r'[a-zA-Z]{3,}', t.lower())) for t in pos)}

    order = sorted(feat, key=lambda q: feat[q]['mismatch_ratio'])
    n = len(order); lo, hi = n // 3, 2 * n // 3
    for i, qid in enumerate(order):
        feat[qid]['slice'] = 'LOW' if i < lo else 'MED' if i < hi else 'HIGH'
    cached = load_or_build_slices(benchmark)
    mism = sum(1 for q in feat if q in cached and feat[q]['slice'] != cached[q])
    outdir = root / 'eval' / 'cache' / 'slices'
    outdir.mkdir(parents=True, exist_ok=True)
    outf = outdir / f'{benchmark}_features.json'
    outf.write_text(json.dumps(feat, indent=2))
    print(f'{benchmark}: wrote {len(feat)} per-query feature rows -> {outf.name}; tercile mismatch vs cached: {mism}')
    return feat

def slice_eval(run, qrels, assigns):
    out = {}
    for s in ['LOW', 'MED', 'HIGH', 'ALL']:
        if s == 'ALL':
            sq = [qid for qid in run if qid in qrels]
        else:
            sq = [qid for qid in run if assigns.get(qid) == s]
        if len(sq) == 0:
            out[s] = {'n': 0, 'ndcg@10': 0.0, 'mrr': 0.0, 'success@1': 0.0}
            continue
        s_run = {qid: run[qid] for qid in sq}
        s_qrels = {qid: qrels[qid] for qid in sq if qid in qrels}
        ndcg, mrr, r1 = metrics(s_run, s_qrels)
        out[s] = {'n': len(sq), 'ndcg@10': ndcg, 'mrr': mrr, 'success@1': r1}
    return out

def bootstrap_hl_gap(run, qrels, assigns, n_boot=1000, seed=42):
    rng=np.random.RandomState(seed)
    ev=pytrec_eval.RelevanceEvaluator(qrels, {'ndcg_cut_10'})
    per_q = ev.evaluate(run)

    lo_qids = [q for q in run if assigns.get(q)=='LOW' and q in per_q]
    hi_qids = [q for q in run if assigns.get(q)=='HIGH' and q in per_q]
    lo_scores = np.array([per_q[q]['ndcg_cut_10'] for q in lo_qids])*100
    hi_scores = np.array([per_q[q]['ndcg_cut_10'] for q in hi_qids])*100

    gap = hi_scores.mean()-lo_scores.mean()

    boot_gaps=np.empty(n_boot)
    for i in range(n_boot):
        lo_s = lo_scores[rng.randint(0,len(lo_scores),size=len(lo_scores))]
        hi_s = hi_scores[rng.randint(0,len(hi_scores),size=len(hi_scores))]
        boot_gaps[i] = hi_s.mean()-lo_s.mean()

    ci_lo=float(np.percentile(boot_gaps, 2.5))
    ci_hi=float(np.percentile(boot_gaps, 97.5))
    sig = (ci_lo>0 and ci_hi>0) or (ci_lo<0 and ci_hi<0)

    return {
        'low_ndcg': round(float(lo_scores.mean()),2),
        'high_ndcg': round(float(hi_scores.mean()),2),
        'gap': round(float(gap),2),
        'ci95': [round(ci_lo,2),round(ci_hi,2)],
        'significant': sig,
    }

if __name__ == '__main__':
    for b in (sys.argv[1:] or ['miracl', 'tydi']):
        persist_features(b)
