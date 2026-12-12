import os,sys,shutil,argparse
from pathlib import Path
from huggingface_hub import snapshot_download

root = Path(__file__).resolve().parent.parent
mdir = root / 'models' / 'base'
tmp_hf = root / 'data' / '.tmp_hf'

#redirect hf cache to project-local temp
os.environ['HF_HOME'] = str(tmp_hf)
os.environ['HF_HUB_CACHE'] = str(tmp_hf)

dl_models = {
    'xlm-roberta-base': {'repo_id': 'FacebookAI/xlm-roberta-base', 'revision': 'e73636d4f797dec63c3081bb6ed5c7b0bb3f2089'},
    'bge-reranker-v2-m3': {'repo_id': 'BAAI/bge-reranker-v2-m3', 'revision': '953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e'},
    'lazarus-e5-small': {'repo_id': 'LazarusNLP/all-indo-e5-small-v4', 'revision': 'ac1d8e6328f8167079ea3b2ba078583f77a2e40a'},
    'lazarus-nusabert-large': {'repo_id': 'LazarusNLP/all-nusabert-large-v4', 'revision': '995bd044a7422b3ce3d4b95d6eb3f44acdffd742'},
    'me5-large': {'repo_id': 'intfloat/multilingual-e5-large', 'revision': '0dc5580a448e4284468b8909bae50fa925907bc5'},
    'mcontriever': {'repo_id': 'facebook/mcontriever-msmarco', 'revision': '9ff6abed2c2fdf32bbbd8b4e98fb10160e317375'},
    'bge-m3': {'repo_id': 'BAAI/bge-m3', 'revision': '5617a9f61b028005a4858fdac845db406aefb181'},
    'jina-colbert-v2': {'repo_id': 'jinaai/jina-colbert-v2', 'revision': '4552c4dc1ffd7d7a635b6a41a1077fe9c9cdd974'},
    'colbert-xm': {'repo_id': 'antoinelouis/colbert-xm', 'revision': '960de711799d210957d18df59c14c59a439b608a'},
}

def dl_one(name,cfg,force=False):
    out_dir = mdir / name
    done_f = out_dir / '.done'
    if done_f.exists() and not force:
        print(f'{name} already done')
        return True

    print(f'downloading {name}')
    tmp_hf.mkdir(parents=True,exist_ok=True)
    try:
        snapshot_download(
            repo_id=cfg['repo_id'],
            revision=cfg['revision'],
            local_dir=str(out_dir),
        )
    except Exception as e:
        print(f'failed {name}: {e}')
        return False

    done_f.write_text('ok')
    print(f'ok {name}')
    return True

def cleanup_tmp():
    if tmp_hf.exists():
        try:
            shutil.rmtree(tmp_hf)
            print('cleaned tmp hf cache')
        except Exception as e:
            print(f'warn: could not clean {tmp_hf}: {e}')

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--models',nargs='+',choices=[*dl_models,'all'],default=['all'],metavar='NAME')
    p.add_argument('--force', action='store_true')
    args=p.parse_args()

    tgts=args.models
    if 'all' in args.models:
        tgts=list(dl_models)

    mdir.mkdir(parents=True, exist_ok=True)
    print('model download, output:', mdir)

    ok=True
    for name in tgts:
        ok &= dl_one(name, dl_models[name], force=args.force)

    cleanup_tmp()

    #generate xlm-roberta-base-colbert with fixed seed
    colbert_dir = mdir / 'xlm-roberta-base-colbert'
    done_f = colbert_dir / '.done'
    if done_f.exists() and not args.force:
        print('xlm-roberta-base-colbert already done')
    elif (mdir / 'xlm-roberta-base' / '.done').exists():
        print('generating xlm-roberta-base-colbert')
        import torch
        torch.manual_seed(42)
        sys.path.insert(0, str(root))
        from src.model import load_colbert
        m = load_colbert(str(mdir / 'xlm-roberta-base'))
        m.save(str(colbert_dir))
        done_f.write_text('ok')
        print('ok xlm-roberta-base-colbert')
        del m
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if not ok:
        print('some failed')
        sys.exit(1)
    print('done')

if __name__ == '__main__':
    main()
