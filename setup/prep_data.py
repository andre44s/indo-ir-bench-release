import os,sys,json,random,gc,gzip,pickle,argparse,shutil,ctypes,functools
from pathlib import Path

print = functools.partial(print, flush=True)

def trim():
    gc.collect()
    try: ctypes.CDLL('libc.so.6').malloc_trim(0)
    except: pass

root = Path(__file__).resolve().parent.parent
ddir = root / 'data' / 'corpora'
hf_cache = root / 'data' / '.hf_cache'

os.environ['HF_HOME'] = str(hf_cache)
os.environ['HF_HUB_CACHE'] = str(hf_cache)
os.environ['HF_DATASETS_CACHE'] = str(hf_cache)

clean = lambda s: s.replace('\t',' ').replace('\n',' ').strip()
seed = 42
nmm_bm25 = 5_000_000
nway_fixed = 32
fn_threshold = 0.85
min_neg = 1

#pinned revisions
rev_mmarco = '6d039c4638c0ba3e46a9cb7b498b145e7edc6230'
rev_miracl = '5be20db9509754dadad47689368639fcec739c00'
rev_hn = 'ace74302cd819935566dc3bca9b0727ec0c46178'

def prep_bm25():
    from datasets import load_dataset
    outdir = root / 'data' / 'triples' / 'bm25'
    outdir.mkdir(parents=True, exist_ok=True)

    #mmarco triples
    done_f = outdir / '.mmarco.done'
    if not done_f.exists():
        print('loading mmarco-id for bm25')
        hf_cache.mkdir(parents=True,exist_ok=True)
        ds = load_dataset('unicamp-dl/mmarco','indonesian',split='train',
                          streaming=True,trust_remote_code=True,revision=rev_mmarco)
        ds = ds.shuffle(seed=seed,buffer_size=50_000)
        rows=[]
        for i,row in enumerate(ds):
            if i >= nmm_bm25: break
            rows.append(row)
        random.seed(seed)
        random.shuffle(rows)
        with open(outdir / 'mmarco_triples.jsonl','w',encoding='utf-8') as f:
            for row in rows:
                triple = {"query": clean(row["query"]),
                          "positive": clean(row["positive"]),
                          "negative": clean(row["negative"])}
                f.write(json.dumps(triple, ensure_ascii=False) + '\n')
        done_f.write_text(str(nmm_bm25))
        print(f'{nmm_bm25:,} triples')
        del ds,rows
    trim()

    #miracl triples
    done_f = outdir / '.miracl.done'
    if not done_f.exists():
        print('loading miracl-train for bm25')
        raw = load_dataset('miracl/miracl','id',split='train',
                           trust_remote_code=True,revision=rev_miracl,
                           cache_dir=str(hf_cache))
        raw = raw.filter(lambda r: len(r['negative_passages']) > 0)
        n=0
        with open(outdir / 'miracl_triples.jsonl','w',encoding='utf-8') as f:
            for r in raw:
                qtxt = clean(r["query"])
                for pos in r['positive_passages']:
                    ptxt = clean((pos.get('title','') + ' ' + pos['text']).strip())
                    for neg in r['negative_passages']:
                        ntxt = clean((neg.get('title','') + ' ' + neg['text']).strip())
                        f.write(json.dumps({"query":qtxt,"positive":ptxt,"negative":ntxt},ensure_ascii=False)+'\n')
                        n+=1
        done_f.write_text(str(n))
        print(f'{n:,} triples')
        del raw
    trim()

def hn_setup():
    score_path = ddir / 'ce_scores.pkl.gz'
    if not score_path.exists():
        from huggingface_hub import hf_hub_download
        hf_cache.mkdir(parents=True,exist_ok=True)
        tmp = hf_hub_download('sentence-transformers/msmarco-hard-negatives',
                              'cross-encoder-ms-marco-MiniLM-L-6-v2-scores.pkl.gz',
                              repo_type='dataset',cache_dir=str(hf_cache),
                              revision=rev_hn)
        shutil.copy2(tmp, score_path)

    print('loading ce scores, needs 8gb ram')
    with gzip.open(score_path,'rb') as f:
        ce = pickle.load(f)

    col_path = ddir / 'mmarco_collection.tsv'
    q_path = ddir / 'mmarco_queries.tsv'
    if not col_path.exists() or not q_path.exists():
        print('error: run download_datasets.py first')
        sys.exit(1)

    print('loading collection and queries')
    #build pid set from ce instead of loading all texts, saves ~3gb
    pid_set = set(pid for qid in ce for pid in ce[qid])

    qmap={}
    with open(q_path,encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t',1)
            if len(parts) < 2: continue
            qid = int(parts[0])
            if qid in ce:
                qmap[qid] = parts[1]

    print('{} pids, {} queries'.format(len(pid_set), len(qmap)))
    trim()
    return ce, pid_set, qmap

def prep_hn():
    from datasets import load_dataset
    outdir = root / 'data' / 'triples' / 'hn'
    outdir.mkdir(parents=True, exist_ok=True)
    done_f = outdir / '.done'
    if done_f.exists(): return

    ce, pid_set, qmap = hn_setup()
    col_size = int((ddir / '.mmarco_collection.done').read_text().strip())
    random.seed(seed)

    hf_cache.mkdir(parents=True,exist_ok=True)
    hn = load_dataset('sentence-transformers/msmarco-hard-negatives',
                      split='train',streaming=True,revision=rev_hn)

    skipped=0
    padded_count=0
    n_needed = nway_fixed - 1
    tuples=[]
    seen=set()

    for row in hn:
        qid = row['qid']
        if qid not in qmap:
            skipped += 1
            continue

        pos = row['pos']
        pos_pid = None
        if pos:
            pos_pid = pos[0]
        if pos_pid is None or pos_pid not in pid_set:
            skipped += 1
            continue

        #skip duplicate qid pos pairs, same ce scores = identical tuple
        if (qid,pos_pid) in seen:
            skipped += 1
            continue

        if qid not in ce:
            skipped += 1
            continue

        pos_set = set(pos)
        scored_negs=[]
        for nid,s in ce[qid].items():
            if s > fn_threshold: continue
            if nid not in pid_set: continue
            if nid in pos_set: continue
            scored_negs.append((nid, s))

        scored_negs.sort(key=lambda x: (-x[1], x[0]))

        if len(scored_negs) < min_neg:
            skipped += 1
            continue

        if len(scored_negs) < n_needed:
            selected = scored_negs[:]
            exclude = set([pos_pid] + [nid for nid,_ in selected])
            pad_pids=[]
            attempts=0
            while len(pad_pids) < n_needed - len(selected) and attempts < n_needed * 20:
                rpid = random.randint(0, col_size - 1)
                if rpid not in exclude:
                    pad_pids.append(rpid)
                    exclude.add(rpid)
                attempts += 1
            for rpid in pad_pids:
                selected.append((rpid, 0.0))
            if len(selected) != n_needed:
                skipped += 1
                continue
            padded_count += 1
        else:
            selected = scored_negs[:n_needed]

        tuples.append((qid, pos_pid, [nid for nid,_ in selected]))
        seen.add((qid,pos_pid))

    print('{} tuples, {} skipped, {} padded'.format(len(tuples), skipped, padded_count))

    del ce, pid_set, seen
    trim()

    #load text for all used pids in one tsv pass
    col_path = ddir / 'mmarco_collection.tsv'
    needed=set()
    for qid,pos_pid,neg_pids in tuples:
        needed.add(pos_pid)
        for nid in neg_pids:
            needed.add(nid)

    pid2txt={}
    rem = set(needed)
    with open(col_path,encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t',1)
            if len(parts) < 2: continue
            pid = int(parts[0])
            if pid in rem:
                pid2txt[pid] = parts[1]
                rem.discard(pid)
                if not rem: break

    if rem:
        #some pad pids not in tsv, drop those tuples
        res=[]
        for t in tuples:
            ok = t[1] not in rem
            if ok:
                for nid in t[2]:
                    if nid in rem:
                        ok = False
                        break
            if ok:
                res.append(t)
        tuples = res

    hn_per_q=5
    trainf = outdir / 'mmarco_triples.jsonl'
    n=0
    with open(trainf,'w',encoding='utf-8') as f:
        for qid,pos_pid,neg_pids in tuples:
            qtxt = clean(qmap[qid])
            ptxt=clean(pid2txt[pos_pid])
            for nid in neg_pids[:hn_per_q]:
                ntxt=clean(pid2txt[nid])
                f.write(json.dumps({"query":qtxt,"positive":ptxt,
                                    "negative":ntxt},ensure_ascii=False)+'\n')
                n += 1

    #print(f'{n} triples from {len(tuples)} queries')
    done_f.write_text(str(n))

    del pid2txt, qmap, tuples
    trim()

def prep_hn_kd():
    from datasets import load_dataset
    outdir = root / 'data' / 'triples' / 'hn_kd'
    outdir.mkdir(parents=True, exist_ok=True)

    trainf = outdir / 'mmarco_train.jsonl'
    queriesf = outdir / 'mmarco_queries.jsonl'
    docsf = outdir / 'mmarco_documents.jsonl'
    done_f = outdir / '.done'
    if done_f.exists(): return

    ce, pid_set, qmap = hn_setup()
    col_size = int((ddir / '.mmarco_collection.done').read_text().strip())
    random.seed(seed)

    hf_cache.mkdir(parents=True,exist_ok=True)
    hn = load_dataset('sentence-transformers/msmarco-hard-negatives',
                      split='train',streaming=True,revision=rev_hn)

    tuples=[]
    skipped=0
    padded_count=0
    n_needed = nway_fixed - 1
    seen=set()

    for row in hn:
        qid = row['qid']
        if qid not in qmap:
            skipped += 1
            continue

        pos = row['pos']
        pos_pid = None
        if pos:
            pos_pid = pos[0]
        if pos_pid is None or pos_pid not in pid_set:
            skipped += 1
            continue

        #skip duplicate qid pos pairs, same ce scores = identical tuple
        if (qid,pos_pid) in seen:
            skipped += 1
            continue

        if qid not in ce:
            skipped += 1
            continue

        pos_score = ce[qid].get(pos_pid, 1.0)

        pos_set = set(pos)
        scored_negs=[]
        for nid,s in ce[qid].items():
            if s > fn_threshold: continue
            if nid not in pid_set: continue
            if nid in pos_set: continue
            scored_negs.append((nid, s))

        scored_negs.sort(key=lambda x: (-x[1], x[0]))

        if len(scored_negs) < min_neg:
            skipped += 1
            continue

        if len(scored_negs) < n_needed:
            selected = scored_negs[:]
            exclude = set([pos_pid] + [nid for nid,_ in selected])
            pad_pids=[]
            attempts=0
            while len(pad_pids) < n_needed - len(selected) and attempts < n_needed * 20:
                rpid = random.randint(0, col_size - 1)
                if rpid not in exclude:
                    pad_pids.append(rpid)
                    exclude.add(rpid)
                attempts += 1
            for rpid in pad_pids:
                selected.append((rpid, 0.0))
            if len(selected) != n_needed:
                skipped += 1
                continue
            padded_count += 1
        else:
            selected = scored_negs[:n_needed]

        tuples.append((qid, pos_pid, pos_score, selected))
        seen.add((qid,pos_pid))

    print('{} tuples, {} skipped, {} padded'.format(len(tuples), skipped, padded_count))

    del ce, pid_set, seen
    trim()

    #load text for all used pids in one tsv pass
    col_path = ddir / 'mmarco_collection.tsv'
    needed=set()
    for qid,pos_pid,pos_score,negs in tuples:
        needed.add(pos_pid)
        for nid,_ in negs:
            needed.add(nid)

    pid2txt={}
    rem = set(needed)
    with open(col_path,encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t',1)
            if len(parts) < 2: continue
            pid = int(parts[0])
            if pid in rem:
                pid2txt[pid] = parts[1]
                rem.discard(pid)
                if not rem: break

    if rem:
        #some pad pids not in tsv, drop those tuples
        res=[]
        for t in tuples:
            ok = t[1] not in rem
            if ok:
                for nid,_ in t[3]:
                    if nid in rem:
                        ok = False
                        break
            if ok:
                res.append(t)
        tuples = res

    #drop rows where pos score <= hardest neg
    bad=0
    kept=[]
    for t in tuples:
        max_neg=max(s for _,s in t[3])
        if t[2]>max_neg:
            kept.append(t)
        else:
            bad+=1
    tuples=kept
    #print(f'dropped {bad} contradictory rows')

    #write output
    used_pids=set()
    for qid,pos_pid,pos_score,negs in tuples:
        used_pids.add(pos_pid)
        for nid,_ in negs:
            used_pids.add(nid)

    sorted_pids = sorted(used_pids)
    pid2seq = {pid: i for i,pid in enumerate(sorted_pids)}

    with open(docsf,'w',encoding='utf-8') as f:
        for i,pid in enumerate(sorted_pids):
            rec = {'document_id': i, 'text': clean(pid2txt[pid])}
            f.write(json.dumps(rec,ensure_ascii=False) + '\n')

    with open(queriesf,'w',encoding='utf-8') as fq, \
         open(trainf,'w',encoding='utf-8') as ft:
        for qi in range(len(tuples)):
            qid,pos_pid,pos_score,negs = tuples[qi]
            fq.write(json.dumps({'query_id': qi, 'text': clean(qmap[qid])},ensure_ascii=False) + '\n')

            doc_ids = [pid2seq[pos_pid]]
            scores = [float(pos_score)]
            for nid,s in negs:
                doc_ids.append(pid2seq[nid])
                scores.append(float(s))

            assert len(doc_ids) == nway_fixed
            assert len(scores) == nway_fixed
            ft.write(json.dumps({"query_id": qi, "document_ids": doc_ids, "scores": scores}) + '\n')

    print('{} queries, {} documents'.format(len(tuples), len(sorted_pids)))
    done_f.write_text(str(len(tuples)))

    del pid2txt, qmap, tuples, pid2seq, sorted_pids
    trim()

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--variant',required=True,choices=['bm25','hn','hn_kd','all'])
    args=p.parse_args()

    if args.variant in ('bm25','all'):
        prep_bm25()
    trim()
    if args.variant in ('hn','all'):
        prep_hn()
    trim()
    if args.variant in ('hn_kd','all'):
        prep_hn_kd()
    trim()
    print('done')

if __name__ == '__main__':
    main()
