import sys,os,json,time,argparse,functools,gzip,io
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.data import load_full,load_tydi
from src.morph import load_or_build_slices
from src.evaluator import run_to_results, write_result, ensure_cache_dirs

print=functools.partial(print,flush=True)

root = Path(__file__).resolve().parent.parent
cache_dir = root / 'eval' / 'cache' / 'proprietary'
batch_jobs_dir = cache_dir / 'batch_jobs'
raw_responses_dir = cache_dir / 'raw_responses'

PRICING = {
    ('openai','text-embedding-3-large'): {'std': 0.13, 'batch': 0.065, 'free_tokens': 0},
    ('openai','text-embedding-3-small'): {'std': 0.02, 'batch': 0.01,  'free_tokens': 0},
    ('voyage','voyage-3-large'):         {'std': 0.18, 'batch': 0.12,  'free_tokens': 0},
    ('cohere','embed-v4.0'):             {'std': 0.12, 'batch': 0.12,  'free_tokens': 0},
}

BATCH_SUPPORTED={'openai': True, 'voyage': False, 'cohere': False}

OAI_CHUNK = 50_000
SYNC_BS = 96
SYNC_CONC=4
POLL_SEC=60

def litellm_model(provider,model):
    return model if provider == 'openai' else f'{provider}/{model}'

def input_type_kwargs(provider, role):
    if provider == 'cohere':
        return {'input_type': 'search_document' if role == 'doc' else 'search_query'}
    if provider == 'voyage':
        return {'input_type': 'document' if role == 'doc' else 'query'}
    return {}

def cache_paths(provider, model, benchmark, role):
    safe_model = model.replace('/', '_').replace('.', '_')
    prefix=f'{provider}_{safe_model}_{benchmark}_{role}s'
    return {
        'prefix': prefix,
        'npy':    cache_dir / f'{prefix}.npy',
        'meta':   cache_dir / f'{prefix}.meta.json',
        'jobs':   batch_jobs_dir / f'{prefix}.json',
        'raw':    raw_responses_dir / f'{prefix}.jsonl.gz',
        'part':   cache_dir / f'{prefix}.partial.npy',
        'partidx':cache_dir / f'{prefix}.partial.idx.json',
    }

def load_cached(paths,expected_n,expected_meta):
    if not paths['npy'].exists() or not paths['meta'].exists():
        return None
    meta = json.loads(paths['meta'].read_text())
    if meta.get('n') != expected_n:
        return None
    for k, v in expected_meta.items():
        if meta.get(k) != v:
            return None
    print(f'reusing cached {paths["npy"].name}')
    return np.load(paths['npy'])

def save_npy_and_meta(embs,paths,meta_extra):
    cache_dir.mkdir(parents=True,exist_ok=True)
    np.save(paths['npy'], embs)
    meta={'n': int(len(embs)), 'dim': int(embs.shape[1]), **meta_extra}
    paths['meta'].write_text(json.dumps(meta, indent=2))
    for p in ('part','partidx'):
        if paths[p].exists():
            paths[p].unlink()

def count_tokens(texts):
    import tiktoken
    enc=tiktoken.get_encoding('cl100k_base')
    return sum(len(enc.encode(t)) for t in texts)

def estimate_cost(n_tokens,provider,model,use_batch):
    pr=PRICING[(provider, model)]
    rate=pr['batch'] if use_batch else pr['std']
    billable=max(0, n_tokens - pr.get('free_tokens', 0))
    return billable * rate / 1_000_000,rate,billable

def _oai_build_jsonl(texts,model,base_idx):
    lines = []
    for i, t in enumerate(texts):
        body={'model': model, 'input': t, 'encoding_format': 'float'}
        lines.append(json.dumps({
            'custom_id': str(base_idx + i),
            'method': 'POST',
            'url': '/v1/embeddings',
            'body': body,
        }))
    return '\n'.join(lines) + '\n'

def encode_openai_batch(texts, model, paths, max_wait_min):
    import litellm
    batch_jobs_dir.mkdir(parents=True,exist_ok=True)
    raw_responses_dir.mkdir(parents=True, exist_ok=True)

    if paths['jobs'].exists():
        state=json.loads(paths['jobs'].read_text())
        if state.get('n_texts') != len(texts) or state.get('model') != model:
            raise RuntimeError(f'existing batch state in {paths["jobs"]} does not match current inputs')
        print(f'resuming {len(state["chunks"])} batches from {paths["jobs"].name}')
    else:
        state = {'model': model, 'n_texts': len(texts), 'chunks': []}
        for start in range(0, len(texts), OAI_CHUNK):
            chunk=texts[start:start + OAI_CHUNK]
            jsonl=_oai_build_jsonl(chunk, model, base_idx=start)
            fobj = litellm.create_file(
                file=('batch.jsonl', io.BytesIO(jsonl.encode('utf-8'))),
                purpose='batch',
                custom_llm_provider='openai',
            )
            batch=litellm.create_batch(
                completion_window='24h',
                endpoint='/v1/embeddings',
                input_file_id=fobj.id,
                custom_llm_provider='openai',
            )
            state['chunks'].append({
                'base_idx': start,
                'n': len(chunk),
                'input_file_id': fobj.id,
                'batch_id': batch.id,
                'status': 'submitted',
            })
            paths['jobs'].write_text(json.dumps(state, indent=2))
            print(f'submitted batch {batch.id} for [{start}:{start+len(chunk)}]')

    started_at = time.time()
    while True:
        all_done = True
        for c in state['chunks']:
            if c.get('status') == 'completed':
                continue
            b = litellm.retrieve_batch(batch_id=c['batch_id'], custom_llm_provider='openai')
            c['status']=b.status
            if b.status == 'completed':
                c['output_file_id']=b.output_file_id
            elif b.status in ('failed','cancelled','expired'):
                raise RuntimeError(f'batch {c["batch_id"]} ended in status {b.status}')
            else:
                all_done = False
        paths['jobs'].write_text(json.dumps(state, indent=2))
        if all_done:
            break
        elapsed = (time.time() - started_at) / 60
        statuses=', '.join(c['status'] for c in state['chunks'])
        print(f'poll {elapsed:.1f}min: {statuses}')
        if elapsed > max_wait_min:
            print(f'timed out at {max_wait_min}min, rerun to resume from saved jobs')
            sys.exit(0)
        time.sleep(POLL_SEC)

    embs=None
    filled=np.zeros(len(texts), dtype=bool)
    raw_chunks = []
    for c in state['chunks']:
        content=litellm.file_content(file_id=c['output_file_id'], custom_llm_provider='openai').content
        if isinstance(content,bytes):
            content = content.decode('utf-8')
        raw_chunks.append(content)
        for line in content.splitlines():
            if not line.strip():
                continue
            resp = json.loads(line)
            if resp.get('error'):
                raise RuntimeError(f'batch line error: {resp["error"]}')
            gid = int(resp['custom_id'])
            data=resp['response']['body']['data']
            assert len(data) == 1, 'expected single-input requests'
            vec=np.asarray(data[0]['embedding'], dtype=np.float32)
            if embs is None:
                embs = np.zeros((len(texts),len(vec)),dtype=np.float32)
            if filled[gid]:
                raise RuntimeError(f'duplicate embedding for custom_id={gid}')
            embs[gid] = vec
            filled[gid] = True

    missing = np.where(~filled)[0]
    if len(missing) > 0:
        raise RuntimeError(
            f'OpenAI batch output incomplete: {len(missing)}/{len(texts)} embeddings missing. '
            f'first missing custom_ids: {missing[:5].tolist()}'
        )

    with gzip.open(paths['raw'], 'wt') as f:
        for chunk_content in raw_chunks:
            f.write(chunk_content)
            if not chunk_content.endswith('\n'):
                f.write('\n')
    return embs

def encode_sync(texts, provider, model, role, paths):
    import litellm
    n=len(texts)
    embs = None
    completed = set()
    if paths['part'].exists() and paths['partidx'].exists():
        info=json.loads(paths['partidx'].read_text())
        if info.get('n_texts') == n and info.get('model') == model and info.get('role') == role:
            embs=np.load(paths['part'])
            completed=set(int(x) for x in info.get('completed_starts', []))
            print(f'resuming sync: {len(completed)} chunks done, {n} total')

    lm = litellm_model(provider,model)
    extra = input_type_kwargs(provider,role)

    oai_enc = None
    if provider == 'openai':
        import tiktoken
        oai_enc = tiktoken.get_encoding('cl100k_base')

    def truncate_oai(bt, max_tok=8000):
        out=[]
        for t in bt:
            ids=oai_enc.encode(t)
            if len(ids) > max_tok:
                t = oai_enc.decode(ids[:max_tok])
            out.append(t)
        return out

    def call(bt):
        if oai_enc is not None:
            bt = truncate_oai(bt)
        last_err=None
        for attempt in range(10):
            try:
                return litellm.embedding(model=lm,input=bt,**extra)
            except Exception as e:
                last_err=e
                msg = str(e).lower()
                if any(s in msg for s in ['rate', '429', 'tpm', '500', '502', '503', '504', 'timeout', 'temporary', 'connection', 'disconnect', 'internal server', 'apiconnection', 'internalserver']):
                    time.sleep(5 + attempt * 5)
                    continue
                raise
        raise last_err

    all_starts=list(range(0, n, SYNC_BS))
    todo=[i for i in all_starts if i not in completed]
    if not todo and embs is not None:
        return embs

    INFLIGHT = SYNC_CONC * 4
    todo_iter=iter(todo)
    in_flight = {}
    since_save = 0

    def submit_one():
        try:
            j=next(todo_iter)
        except StopIteration:
            return False
        in_flight[ex.submit(call, texts[j:j+SYNC_BS])] = j
        return True

    with ThreadPoolExecutor(max_workers=SYNC_CONC) as ex:
        for _ in range(INFLIGHT):
            if not submit_one():
                break

        while in_flight:
            done, _ = wait(in_flight, return_when=FIRST_COMPLETED)
            for fut in done:
                i = in_flight.pop(fut)
                r=fut.result()
                vecs = [np.asarray(d['embedding'], dtype=np.float32) for d in r['data']]
                if embs is None:
                    embs = np.zeros((n, len(vecs[0])), dtype=np.float32)
                for k, v in enumerate(vecs):
                    embs[i + k]=v
                completed.add(i)
                since_save += len(vecs)
                del r,vecs,fut
                submit_one()
                if since_save >= 5000:
                    np.save(paths['part'], embs)
                    paths['partidx'].write_text(json.dumps({
                        'n_texts': n, 'model': model, 'role': role,
                        'completed_starts': sorted(completed),
                    }))
                    since_save = 0
                    print(f'partial {len(completed)}/{len(all_starts)}')

    missing = [i for i in all_starts if i not in completed]
    if missing:
        raise RuntimeError(f'sync encode incomplete: {len(missing)} chunks, first={missing[:3]}')
    return embs

def normalize(embs):
    norms=np.sqrt(np.einsum('ij,ij->i', embs, embs))[:, None].astype(embs.dtype)
    norms[norms == 0] = 1.0
    embs /= norms
    return embs

def retrieve_cosine(q_embs,d_embs,docids,qids,k=100):
    run = {}
    chunk = 64
    for i in range(0, len(qids), chunk):
        q = q_embs[i:i+chunk]
        scores = q @ d_embs.T
        idx = np.argsort(-scores,axis=1)[:,:k]
        for j in range(len(q)):
            top=idx[j]
            run[qids[i+j]] = {docids[t]: float(scores[j, t]) for t in top}
    return run

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--provider', required=True, choices=['openai','voyage','cohere'])
    p.add_argument('--model', required=True)
    p.add_argument('--name', default=None)
    p.add_argument('--benchmark', default='miracl', choices=['miracl','tydi'])
    p.add_argument('--batch', action='store_true', default=True)
    p.add_argument('--no_batch', action='store_false', dest='batch')
    p.add_argument('--dry_run', action='store_true')
    p.add_argument('--confirm_cost', action='store_true')
    p.add_argument('--max_wait_min', type=int, default=60)
    p.add_argument('--k', type=int, default=100)
    args = p.parse_args()

    key=(args.provider,args.model)
    if key not in PRICING:
        print(f'unknown provider/model {key}')
        sys.exit(1)

    if args.name is None:
        args.name=f'{args.provider}_{args.model.replace(".","_").replace("-","_")}'

    ensure_cache_dirs()
    cache_dir.mkdir(parents=True,exist_ok=True)

    use_batch = args.batch and BATCH_SUPPORTED.get(args.provider, False)

    slice_bench='miracl' if args.benchmark.startswith('miracl') else 'tydi'
    assigns=load_or_build_slices(slice_bench)

    if args.benchmark == 'miracl':
        queries, docids, corpus, qrels = load_full()
    else:
        queries,docids,corpus,qrels = load_tydi()
    qtexts=list(queries.values())
    qids=list(queries.keys())
    print(f'{len(queries)} queries, {len(docids)} docs')

    t0 = time.time()
    n_doc_tok = count_tokens(corpus)
    n_q_tok=count_tokens(qtexts)
    total=n_doc_tok + n_q_tok
    cost, rate, billable = estimate_cost(total, args.provider, args.model, use_batch)
    print(f'tokens: doc {n_doc_tok:,} + query {n_q_tok:,} = {total:,} (billable {billable:,})')
    print(f'rate ${rate}/1M ({"batch" if use_batch else "std"}), est ${cost:.2f}, tokencount took {time.time()-t0:.1f}s')

    env_key={'openai':'OPENAI_API_KEY','voyage':'VOYAGE_API_KEY','cohere':'COHERE_API_KEY'}[args.provider]
    if not os.environ.get(env_key):
        print(f'{env_key} not set')
        sys.exit(1)

    try:
        import litellm
        probe = litellm.embedding(
            model=litellm_model(args.provider, args.model),
            input=['hi'],
            **input_type_kwargs(args.provider, 'doc'),
        )
        print(f'auth ok, dim={len(probe["data"][0]["embedding"])}')
    except Exception as e:
        print(f'auth failed: {type(e).__name__}: {e}')
        sys.exit(1)

    if args.dry_run:
        return
    if not args.confirm_cost:
        print('need --confirm_cost')
        return

    d_paths = cache_paths(args.provider, args.model, args.benchmark, 'doc')
    d_meta={'model': args.model, 'provider': args.provider}
    d_embs=load_cached(d_paths,len(corpus),d_meta)
    if d_embs is None:
        print(f'encoding {len(corpus)} docs ({"batch" if use_batch else "sync"})')
        if use_batch:
            d_embs = encode_openai_batch(corpus,args.model,d_paths,args.max_wait_min)
        else:
            d_embs = encode_sync(corpus, args.provider, args.model, 'doc', d_paths)
        save_npy_and_meta(d_embs, d_paths, {**d_meta, 'role': 'doc', 'used_batch': use_batch})

    q_paths=cache_paths(args.provider, args.model, args.benchmark, 'query')
    q_meta = {'model': args.model, 'provider': args.provider}
    q_embs = load_cached(q_paths,len(qtexts),q_meta)
    if q_embs is None:
        print(f'encoding {len(qtexts)} queries')
        q_embs=encode_sync(qtexts, args.provider, args.model, 'query', q_paths)
        save_npy_and_meta(q_embs, q_paths, {**q_meta, 'role': 'query', 'used_batch': False})

    if d_embs.dtype != np.float32:
        d_embs = d_embs.astype(np.float32)
    d_embs=normalize(d_embs)
    q_embs = normalize(q_embs.astype(np.float32))

    t_ret=time.time()
    run=retrieve_cosine(q_embs,d_embs,docids,qids,k=args.k)
    latency = (time.time() - t_ret) / max(len(qids),1) * 1000

    results=run_to_results(run, qrels, assigns, do_bootstrap=True)
    results['overall']['latency_ms_per_query'] = round(latency, 1)

    record = {
        'model': args.name,
        'benchmark': args.benchmark,
        'arch': 'proprietary',
        'model_path': f'{args.provider}/{args.model}',
        'config': {
            'provider': args.provider,
            'model': args.model,
            'used_batch': use_batch,
            'k': args.k,
            'n_doc_tokens': n_doc_tok,
            'n_query_tokens': n_q_tok,
            'billed_tokens_estimate': billable,
            'estimated_cost_usd': round(cost, 2),
        },
        'n_queries': len(qids),
        'corpus_size': len(docids),
        **results,
    }
    outf=write_result(record,args.name,args.benchmark)

    ov=results['overall']; sl = results['slices']
    print(f'\n{args.name} on {args.benchmark}: ndcg@10={ov["ndcg@10"]:.2f}  mrr={ov["mrr"]:.2f}  success@1={ov["success@1"]:.2f}')
    print(f'h-l gap: {sl["hl_gap"]["gap"]:+.2f}  [{sl["hl_gap"]["ci95"][0]:.2f}, {sl["hl_gap"]["ci95"][1]:.2f}]{"*" if sl["hl_gap"]["significant"] else ""}')
    print(f'saved {outf}')

if __name__ == '__main__':
    main()
