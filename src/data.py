import functools
from pathlib import Path
from datasets import load_dataset

print = functools.partial(print, flush=True)

root = Path(__file__).resolve().parent.parent
hf_cache = str(root / 'data' / '.hf_cache')

rev_miracl = '5be20db9509754dadad47689368639fcec739c00'
rev_miracl_corpus = 'd921ec7e349ce0d28daf30b2da9da5ee698bef0d'
rev_mrtydi = '1d43c80218d06d0ef80f5b172ccabd848b948bc1'
rev_mrtydi_corpus = '3a3aa212bbe94a8cc0dc858710a3dad49d532054'

def load_small():
    ds = load_dataset('miracl/miracl', 'id', split='dev',
                      trust_remote_code=True, revision=rev_miracl,
                      cache_dir=hf_cache)
    dmap,queries,qrels={},{},{}
    for row in ds:
        qid = row['query_id']
        queries[qid] = row['query']
        qrels[qid]={}
        for p in row['positive_passages']:
            dmap[p['docid']] = (p.get('title','') + ' ' + p['text']).strip()
            qrels[qid][p['docid']] = 1
        for p in row['negative_passages']:
            dmap[p['docid']] = (p.get('title','') + ' ' + p['text']).strip()
    docids = list(dmap.keys())
    return queries, docids, [dmap[d] for d in docids], qrels

def load_tydi():
    ds = load_dataset('castorini/mr-tydi', 'indonesian', split='dev',
                      trust_remote_code=True, revision=rev_mrtydi,
                      cache_dir=hf_cache)
    queries,qrels={},{}
    for row in ds:
        qid = row['query_id']
        queries[qid] = row['query']
        qrels[qid] = {}
        for p in row['positive_passages']:
            qrels[qid][p['docid']] = 1
    corpus_ds = load_dataset('castorini/mr-tydi-corpus', 'indonesian', split='train',
                             trust_remote_code=True, revision=rev_mrtydi_corpus,
                             cache_dir=hf_cache)
    docids=[]
    corpus=[]
    for row in corpus_ds:
        docids.append(row['docid'])
        corpus.append((row.get('title','') + ' ' + row['text']).strip())
    return queries, docids, corpus, qrels

def load_full():
    ds=load_dataset('miracl/miracl', 'id', split='dev',
                    trust_remote_code=True, revision=rev_miracl,
                    cache_dir=hf_cache)
    queries,qrels={},{}
    for row in ds:
        qid = row['query_id']
        queries[qid] = row['query']
        qrels[qid] = {}
        for p in row['positive_passages']:
            qrels[qid][p['docid']] = 1
    corpus_ds = load_dataset('miracl/miracl-corpus', 'id', split='train',
                             trust_remote_code=True, revision=rev_miracl_corpus,
                             cache_dir=hf_cache)
    docids=[]
    corpus=[]
    for row in corpus_ds:
        docids.append(row['docid'])
        corpus.append((row.get('title','') + ' ' + row['text']).strip())
    return queries, docids, corpus, qrels
