import sys,json
from pathlib import Path

root = Path(__file__).resolve().parent.parent
ok_all = True

def check(name,ok,detail=''):
    global ok_all
    tag = 'fail'
    if ok:
        tag = 'ok'
    out = f'  [{tag:>4s}]  {name}'
    if detail:
        out = out + f'  ({detail})'
    print(out)
    if not ok: ok_all = False

def count_lines(p):
    n=0
    with open(p,encoding='utf-8') as f:
        for _ in f: n += 1
    return n

def main():
    print('checking setup artifacts\n')

    for m in ['xlm-roberta-base','bge-reranker-v2-m3']:
        p = root / 'models' / 'base' / m / 'config.json'
        check(m, p.exists())

    for fname,expect in [('mmarco_collection.tsv',8_800_000),
                         ('mmarco_queries.tsv',800_000)]:
        p = root / 'data' / 'corpora' / fname
        if not p.exists():
            check(fname, False, 'missing')
            continue
        n = count_lines(p)
        check(fname, n > expect, f'{n:,} lines')

    for name in ['miracl_corpus','miracl_dev','miracl_train',
                 'mrtydi_dev','mrtydi_corpus']:
        done_f = root / 'data' / 'corpora' / f'.{name}.done'
        check(name, done_f.exists())

    ce = root / 'data' / 'corpora' / 'ce_scores.pkl.gz'
    if ce.exists():
        check('ce_scores.pkl.gz', True, '%.1fgb' % (ce.stat().st_size/1e9))
    else:
        check('ce_scores.pkl.gz', False, 'missing')

    hn = root / 'data' / 'triples' / 'hn'
    p = hn/'mmarco_triples.jsonl'
    if not p.exists():
        check('hn/mmarco_triples.jsonl',False,'missing')
    else:
        n=count_lines(p)
        with open(p) as f:
            row=json.loads(f.readline())
        keys_ok=all(k in row for k in ['query','positive','negative'])
        check('hn/mmarco_triples.jsonl', n>100_000 and keys_ok, f'{n:,} lines')

    bm25 = root / 'data' / 'triples' / 'bm25'
    for fname,minl in [('mmarco_triples.jsonl',1_500_000),('miracl_triples.jsonl',3000)]:
        p = bm25 / fname
        if not p.exists():
            check('bm25/'+fname, False, 'missing')
            continue
        n = count_lines(p)
        #parse first row
        with open(p) as f:
            row = json.loads(f.readline())
        keys_ok = all(k in row for k in ['query','positive','negative'])
        check('bm25/'+fname, n > minl and keys_ok, f'{n:,} lines')

    kd = root / 'data' / 'triples' / 'hn_kd'
    kd_counts={}
    for fname,keys,minl in [('mmarco_train.jsonl',['query_id','document_ids','scores'],300_000),
                            ('mmarco_queries.jsonl',['query_id','text'],300_000),
                            ('mmarco_documents.jsonl',['document_id','text'],0)]:
        p = kd / fname
        if not p.exists():
            check('hn_kd/'+fname, False, 'missing')
            continue
        n = count_lines(p)
        kd_counts[fname] = n
        with open(p) as f:
            row = json.loads(f.readline())
        has_keys = all(k in row for k in keys)
        detail = '%d lines' % n
        if 'document_ids' in row:
            nway = len(row['document_ids'])
            detail += ', nway=%d' % nway
            check('hn_kd/'+fname, n > minl and has_keys and nway == 32, detail)
        else:
            check('hn_kd/'+fname, n > minl and has_keys, detail)
    if 'mmarco_train.jsonl' in kd_counts and 'mmarco_queries.jsonl' in kd_counts:
        t = kd_counts['mmarco_train.jsonl']
        q = kd_counts['mmarco_queries.jsonl']
        check('hn_kd/train==queries', t == q, '%d vs %d' % (t,q))

    bge=root/'data'/'triples'/'hn_bge'
    p=bge/'mmarco_train.jsonl'
    if not p.exists():
        check('hn_bge/mmarco_train.jsonl', False,'missing')
    else:
        n=count_lines(p)
        with open(p) as f:
            row = json.loads(f.readline())
        has_keys=all(k in row for k in ['query_id','document_ids','scores'])
        nw=len(row['document_ids']) if 'document_ids' in row else 0
        sorted_ok = all(row['scores'][i]>=row['scores'][i+1] for i in range(1,len(row['scores'])-1))
        no_contra = row['scores'][0]>max(row['scores'][1:])
        detail = f'{n:,} lines, nway={nw}'
        check('hn_bge/mmarco_train.jsonl', n>200_000 and has_keys and sorted_ok and no_contra, detail)

    print()
    if not ok_all:
        print('some checks failed')
        sys.exit(1)
    print('all good')

if __name__ == '__main__':
    main()
