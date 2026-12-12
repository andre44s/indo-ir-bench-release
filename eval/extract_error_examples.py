import sys, json, re, functools
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

print = functools.partial(print, flush=True)

root = Path(__file__).resolve().parent.parent

#morph helpers, mirrors src/morph.py

def get_stemmer():
    from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
    return StemmerFactory().create_stemmer()

_stem_cache = {}
_stemmer = None

def stem(w):
    global _stemmer
    if _stemmer == None:
        _stemmer = get_stemmer()
    if w not in _stem_cache:
        _stem_cache[w] = _stemmer.stem(w)
    return _stem_cache[w]

def identify_affix_type(surface, root_form):
    #returns a label like 'meN-', '-kan', 'ke-...-an' or a generic fallback
    if surface == root_form:
        return 'no_affix'
    s = surface.lower()
    r = root_form.lower()
    prefixes = [
        ('meN-', r'(?:mem|men|meng|meny|me)' + re.escape(r)),
        ('ber-', r'ber' + re.escape(r)),
        ('di-',  r'di' + re.escape(r)),
        ('ke-',  r'ke' + re.escape(r)),
        ('ter-', r'ter' + re.escape(r)),
        ('pe-',  r'(?:pem|pen|peng|peny|pe)' + re.escape(r)),
    ]
    suffixes = [
        ('-kan', re.escape(r) + r'kan'),
        ('-an',  re.escape(r) + r'an'),
        ('-i',   re.escape(r) + r'i'),
    ]
    circumfixes = [
        ('ke-...-an', r'ke' + re.escape(r) + r'an'),
        ('pe-...-an', r'(?:pem|pen|peng|peny|pe)' + re.escape(r) + r'an'),
        ('pe-...-i',  r'(?:pem|pen|peng|peny|pe)' + re.escape(r) + r'i'),
    ]
    for label, pat in circumfixes:
        if re.fullmatch(pat, s):
            return label
    for label, pat in prefixes:
        if re.fullmatch(pat, s):
            return label
    for label, pat in suffixes:
        if re.fullmatch(pat, s):
            return label
    return f'affix (surface={surface!r}, root={root_form!r})'

def mismatch_words(query_text, passage_text):
    q_words = re.findall(r'[a-zA-Z]{3,}', query_text.lower())
    q_pairs = [(w, stem(w)) for w in q_words]
    q_root2surf = {r: s for s, r in q_pairs}

    p_words = re.findall(r'[a-zA-Z]{3,}', passage_text.lower())
    p_root2surfs = defaultdict(set)
    for w in p_words:
        p_root2surfs[stem(w)].add(w)

    mismatches = []
    seen_roots = set()
    for qroot, qsurf in q_root2surf.items():
        if qroot in p_root2surfs and qsurf not in p_root2surfs[qroot] and qroot not in seen_roots:
            for psurf in sorted(p_root2surfs[qroot]):
                affix = identify_affix_type(qsurf, qroot)
                p_affix = identify_affix_type(psurf, qroot)
                mismatches.append({
                    'root': qroot,
                    'query_surface': qsurf,
                    'passage_surface': psurf,
                    'query_affix_type': affix,
                    'passage_affix_type': p_affix,
                })
            seen_roots.add(qroot)
    return mismatches

probe_models = ['bm25','bm25_nostem','bge_m3_dense','jina_colbert_v2','cohere_embed_v4']

def load_pq(model, benchmark='miracl'):
    fp = root / 'eval' / 'results' / f'{model}_{benchmark}.json'
    if not fp.exists():
        return {}
    return json.loads(fp.read_text()).get('per_query_ndcg10', {})

def main():
    from src.data import load_full
    from src.morph import load_or_build_slices

    assigns = load_or_build_slices('miracl')
    queries, docids, corpus, qrels = load_full()
    print(f'{len(queries)} queries, {len(docids)} docs')
    doc_text = {did: txt for did, txt in zip(docids, corpus)}

    pq = {m: load_pq(m) for m in probe_models}

    high_qids = [q for q, sl in assigns.items() if sl == 'HIGH' and q in queries and q in qrels]
    print(f'{len(high_qids)} HIGH-slice queries')

    cands = []
    for qid in high_qids:
        rel = [d for d in qrels[qid] if d in doc_text]
        if not rel:
            continue
        ptext = doc_text[rel[0]]
        mm = mismatch_words(queries[qid], ptext)
        if not mm:
            continue
        scores = {m: pq[m].get(qid) for m in probe_models}
        cands.append({
            'query_id': qid,
            'query_text': queries[qid],
            'rel_docid': rel[0],
            'passage_snippet': ptext[:300],
            'n_mismatches': len(mm),
            'mismatches': mm,
            'ndcg@10': {m: scores[m] for m in probe_models},
        })

    cands.sort(key=lambda c: -c['n_mismatches'])
    top_n = min(10, len(cands))
    print(f'{len(cands)} HIGH queries with surface mismatches; top {top_n}:\n')
    for i, c in enumerate(cands[:top_n]):
        sc = '  '.join(f'{m}={c["ndcg@10"][m]}' for m in probe_models)
        print(f'{i+1}. [{c["n_mismatches"]} mm] {c["query_text"]}')
        print(f'     ndcg@10: {sc}')
        for m in c['mismatches'][:4]:
            print(f'     root={m["root"]!r} q={m["query_surface"]!r}({m["query_affix_type"]}) p={m["passage_surface"]!r}({m["passage_affix_type"]})')

    outf = root / 'eval' / 'results' / 'error_examples.json'
    out = {
        'description': 'HIGH morphological-mismatch miracl queries with per-model ndcg@10, ranked by number of surface mismatches',
        'probe_models': probe_models,
        'n_high_with_mismatch': len(cands),
        'top_examples': cands[:top_n],
    }
    outf.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f'\nsaved {top_n} examples to {outf}')

if __name__ == '__main__':
    main()
