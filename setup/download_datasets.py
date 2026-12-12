import os,sys,json,shutil,argparse
from pathlib import Path
from huggingface_hub import hf_hub_download

root = Path(__file__).resolve().parent.parent
ddir = root / 'data' / 'corpora'
hf_cache = root / 'data' / '.hf_cache'

os.environ['HF_HOME'] = str(hf_cache)
os.environ['HF_HUB_CACHE'] = str(hf_cache)
os.environ['HF_DATASETS_CACHE'] = str(hf_cache)

clean = lambda s: s.replace('\t',' ').replace('\n',' ').strip()

#pinned revisions
rev_mmarco = '6d039c4638c0ba3e46a9cb7b498b145e7edc6230'
rev_miracl_corpus = 'd921ec7e349ce0d28daf30b2da9da5ee698bef0d'
rev_miracl = '5be20db9509754dadad47689368639fcec739c00'
rev_mrtydi = '1d43c80218d06d0ef80f5b172ccabd848b948bc1'
rev_mrtydi_corpus = '3a3aa212bbe94a8cc0dc858710a3dad49d532054'
rev_hn = 'ace74302cd819935566dc3bca9b0727ec0c46178'

def dl_mmarco_collection():
    from datasets import load_dataset
    done_f = ddir / '.mmarco_collection.done'
    if done_f.exists(): return True
    print('downloading mmarco collection')
    ds = load_dataset('unicamp-dl/mmarco','collection-indonesian',
                      split='collection',streaming=True,
                      trust_remote_code=True,revision=rev_mmarco)
    n=0
    with open(ddir / 'mmarco_collection.tsv','w',encoding='utf-8') as f:
        for row in ds:
            f.write(f'{row["id"]}\t{clean(row["text"])}\n')
            n += 1
    done_f.write_text(str(n))
    print(f'{n:,} passages')
    return True

def dl_mmarco_queries():
    from datasets import load_dataset
    done_f = ddir / '.mmarco_queries.done'
    if done_f.exists(): return True
    print('downloading mmarco queries')
    ds = load_dataset('unicamp-dl/mmarco','queries-indonesian',
                      split='train',streaming=True,
                      trust_remote_code=True,revision=rev_mmarco)
    n=0
    with open(ddir / 'mmarco_queries.tsv','w',encoding='utf-8') as f:
        for row in ds:
            f.write(f'{row["id"]}\t{clean(row["text"])}\n')
            n += 1
    done_f.write_text(str(n))
    print(f'{n:,} queries')
    return True

def dl_miracl_corpus():
    from datasets import load_dataset
    done_f = ddir / '.miracl_corpus.done'
    if done_f.exists(): return True
    print('caching miracl corpus')
    ds = load_dataset('miracl/miracl-corpus','id',split='train',
                      trust_remote_code=True,revision=rev_miracl_corpus)
    done_f.write_text(str(len(ds)))
    print(f'{len(ds):,} passages cached')
    return True

def dl_miracl_dev():
    from datasets import load_dataset
    done_f = ddir / '.miracl_dev.done'
    if done_f.exists(): return True
    print('caching miracl dev')
    ds = load_dataset('miracl/miracl','id',split='dev',
                      trust_remote_code=True,revision=rev_miracl)
    done_f.write_text(str(len(ds)))
    print(f'{len(ds):,} queries cached')
    return True

def dl_miracl_train():
    from datasets import load_dataset
    done_f = ddir / '.miracl_train.done'
    if done_f.exists(): return True
    print('caching miracl train')
    ds = load_dataset('miracl/miracl','id',split='train',
                      trust_remote_code=True,revision=rev_miracl)
    done_f.write_text(str(len(ds)))
    print(f'{len(ds):,} queries cached')
    return True

def dl_mrtydi_dev():
    from datasets import load_dataset
    done_f = ddir / '.mrtydi_dev.done'
    if done_f.exists(): return True
    print('caching mr.tydi dev')
    ds = load_dataset('castorini/mr-tydi','indonesian',split='dev',
                      trust_remote_code=True,revision=rev_mrtydi)
    done_f.write_text(str(len(ds)))
    print(f'{len(ds):,} queries cached')
    return True

def dl_mrtydi_corpus():
    from datasets import load_dataset
    done_f = ddir / '.mrtydi_corpus.done'
    if done_f.exists(): return True
    print('caching mr.tydi corpus')
    ds = load_dataset('castorini/mr-tydi-corpus','indonesian',split='train',
                      trust_remote_code=True,revision=rev_mrtydi_corpus)
    done_f.write_text(str(len(ds)))
    print(f'{len(ds):,} passages cached')
    return True

def dl_ce_scores():
    done_f = ddir / '.ce_scores.done'
    if done_f.exists(): return True
    print('downloading ce scores, 1.3gb')
    path = hf_hub_download('sentence-transformers/msmarco-hard-negatives',
                           'cross-encoder-ms-marco-MiniLM-L-6-v2-scores.pkl.gz',
                           repo_type='dataset',revision=rev_hn)
    shutil.copy2(path, ddir / 'ce_scores.pkl.gz')
    done_f.write_text('ok')
    return True

dl_funcs = {
    'mmarco_collection': dl_mmarco_collection,
    'mmarco_queries': dl_mmarco_queries,
    'miracl_corpus': dl_miracl_corpus,
    'miracl_dev': dl_miracl_dev,
    'miracl_train': dl_miracl_train,
    'mrtydi_dev': dl_mrtydi_dev,
    'mrtydi_corpus': dl_mrtydi_corpus,
    'ce_scores': dl_ce_scores,
}

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--only',nargs='+',choices=[*dl_funcs,'all'],default=['all'],metavar='NAME')
    args=p.parse_args()

    tgts = args.only
    if 'all' in args.only:
        tgts = list(dl_funcs)
    ddir.mkdir(parents=True,exist_ok=True)
    hf_cache.mkdir(parents=True,exist_ok=True)

    ok=True
    for name in tgts:
        try:
            ok &= dl_funcs[name]()
        except Exception as e:
            print(f'error: {name}: {e}')
            ok = False

    if not ok:
        sys.exit(1)
    print('done')

if __name__ == '__main__':
    main()
