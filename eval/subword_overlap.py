import sys,json,re,functools,argparse
from pathlib import Path
from collections import defaultdict
import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.morph import load_or_build_slices
from src.data import rev_miracl, rev_mrtydi, rev_mrtydi_corpus, hf_cache

print = functools.partial(print, flush=True)
root = Path(__file__).resolve().parent.parent

#tokenizers we can inspect (the open panel reduces to these three families)
FAMILIES = {
    'xlm-roberta': 'models/base/bge-m3',
    'mbert':       'models/base/mcontriever',
    'nusabert':    'models/base/lazarus-nusabert-large',
}

def norm_pieces(toks):
    #strip the position markers so we compare morpheme content, not word-position:
    #sentencepiece marks word-initial with the lead underscore, wordpiece marks continuation with ##
    out = []
    for t in toks:
        t = t.replace('▁', '').lstrip('#').lower()
        if t:
            out.append(t)
    return out

def mismatch_pairs(query, pos_texts, stem):
    #same root-sharing surface-mismatch detection as src/morph.py, but keep the (root, qsurf, psurf) tuples
    q_words = re.findall(r'[a-zA-Z]{3,}', query.lower())
    q_root2surf = {stem(w): w for w in q_words}
    pairs = []
    for ptext in pos_texts:
        p_root2surfs = defaultdict(set)
        for w in re.findall(r'[a-zA-Z]{3,}', ptext.lower()):
            p_root2surfs[stem(w)].add(w)
        for qroot, qsurf in q_root2surf.items():
            if qroot in p_root2surfs:
                for psurf in p_root2surfs[qroot]:
                    if psurf != qsurf:
                        pairs.append((qroot, qsurf, psurf))
    return pairs

def load_pairs(benchmark, slice_name='HIGH'):
    from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
    stemmer = StemmerFactory().create_stemmer()
    cache = {}
    def stem(w):
        if w not in cache:
            cache[w] = stemmer.stem(w)
        return cache[w]

    assigns = load_or_build_slices(benchmark)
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

    pairs = []
    pvocab = set()  #all passage word stems seen in this slice, for the non-cognate control
    for row in ds:
        if assigns.get(row['query_id']) != slice_name:
            continue
        pos = [t for t in get_pos(row) if t]
        if not pos:
            continue
        pairs.extend(mismatch_pairs(row['query'], pos, stem))
        for ptext in pos:
            for w in re.findall(r'[a-zA-Z]{3,}', ptext.lower()):
                pvocab.add((w, stem(w)))
    #a query-passage root can recur across passages, dedup on the surface pair
    pairs = sorted(set(pairs))

    #matched control: keep each query form, swap the passage form for a random passage word
    #with a different stem (a non-cognate). isolates whether root-sharing pairs overlap
    #more than chance, given the same common-affix background.
    rng = np.random.RandomState(42)
    pv = sorted(pvocab)
    control = []
    for qroot, qsurf, _ in pairs:
        for _ in range(20):
            psurf, proot = pv[rng.randint(len(pv))]
            if proot != qroot and psurf != qsurf:
                control.append((qroot, qsurf, psurf))
                break
    return pairs, control

def analyze(pairs, tok):
    n = len(pairs)
    shares_subword = 0
    root_preserved = 0
    jacc = []
    n_shared = []
    examples = []
    for qroot, qsurf, psurf in pairs:
        qp = set(norm_pieces(tok.tokenize(qsurf)))
        pp = set(norm_pieces(tok.tokenize(psurf)))
        shared = qp & pp
        union = qp | pp
        jacc.append(len(shared) / len(union) if union else 0.0)
        n_shared.append(len(shared))
        if shared:
            shares_subword += 1
        if any(p in qroot or qroot in p for p in shared):
            root_preserved += 1
        examples.append((qroot, qsurf, psurf, sorted(qp), sorted(pp), sorted(shared)))
    return {
        'n_pairs': n,
        'surface_token_match_rate': 0.0,  #by construction: the two forms differ, so exact-token overlap is zero
        'subword_overlap_rate': round(shares_subword / n, 3) if n else 0.0,
        'root_preserved_rate': round(root_preserved / n, 3) if n else 0.0,
        'mean_subword_jaccard': round(float(np.mean(jacc)), 3) if n else 0.0,
        'mean_shared_subwords': round(float(np.mean(n_shared)), 2) if n else 0.0,
    }, examples

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--benchmarks', nargs='+', default=['miracl', 'tydi'])
    ap.add_argument('--slice', default='HIGH')
    args = ap.parse_args()

    toks = {fam: AutoTokenizer.from_pretrained(str(root / path)) for fam, path in FAMILIES.items()}
    out = {'slice': args.slice, 'method': 'root-sharing surface-mismatch query-passage pairs (see src/morph.py); '
           'subword pieces compared after stripping sentencepiece/wordpiece position markers', 'benchmarks': {}}

    for bench in args.benchmarks:
        pairs, control = load_pairs(bench, args.slice)
        print(f'\n=== {bench} {args.slice}: {len(pairs)} unique root-sharing surface-mismatch pairs '
              f'({len(control)} non-cognate control pairs) ===')
        out['benchmarks'][bench] = {'families': {}}
        ex_dump = None
        for fam, tok in toks.items():
            stats, examples = analyze(pairs, tok)
            ctrl, _ = analyze(control, tok)
            stats['control_subword_overlap_rate'] = ctrl['subword_overlap_rate']
            stats['control_root_preserved_rate'] = ctrl['root_preserved_rate']
            out['benchmarks'][bench]['families'][fam] = stats
            print(f'  {fam:12s} subword-overlap {stats["subword_overlap_rate"]:.3f} '
                  f'(ctrl {ctrl["subword_overlap_rate"]:.3f})  '
                  f'root-preserved {stats["root_preserved_rate"]:.3f} '
                  f'(ctrl {ctrl["root_preserved_rate"]:.3f})  '
                  f'surface {stats["surface_token_match_rate"]:.3f}')
            if fam == 'xlm-roberta':
                ex_dump = examples
        #a few illustrative xlm-r rows
        shown = [e for e in ex_dump if e[5]][:8]
        out['benchmarks'][bench]['xlmr_examples'] = [
            {'root': r, 'query_form': q, 'passage_form': p, 'query_pieces': qp, 'passage_pieces': pp, 'shared': sh}
            for r, q, p, qp, pp, sh in shown]
        print('  illustrative xlm-r pairs (shared root pieces):')
        for r, q, p, qp, pp, sh in shown[:5]:
            print(f'    {q:18s} -> {qp}')
            print(f'    {p:18s} -> {pp}   shared={sh}')

    outf = root / 'eval' / 'results' / 'subword_overlap.json'
    outf.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f'\nwrote {outf}')

if __name__ == '__main__':
    main()
