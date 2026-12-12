import os,json
import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm

def pad_and_stack(embs):
    mx = max(e.shape[0] for e in embs)
    dim = embs[0].shape[1]
    t = torch.zeros(len(embs), mx, dim, dtype=torch.float16)
    for i in range(len(embs)):
        t[i,:embs[i].shape[0]] = torch.from_numpy(embs[i])
    return t

def retrieve_bf(q_embs, p_embs, docids, qids, k=100, chunk=20):
    run={}
    n_docs=p_embs.shape[0]
    p_chunk = 512
    for qi_start in tqdm(range(0, len(qids), chunk), desc='colbert retrieve'):
        qi_end=min(qi_start+chunk, len(qids))
        q_batch=q_embs[qi_start:qi_end].cuda()
        all_scores = []
        for pi_start in range(0, n_docs, p_chunk):
            pi_end=min(pi_start+p_chunk, n_docs)
            p_batch=p_embs[pi_start:pi_end].cuda()
            sim=torch.einsum('iqd,jpd->ijqp', q_batch, p_batch)
            #zeros will win max without this
            pad_mask = (p_batch.abs().sum(dim=-1) == 0)
            sim.masked_fill_(pad_mask[None, :, None, :], float('-inf'))
            max_sim=sim.max(dim=-1).values
            scores=max_sim.sum(dim=-1)
            all_scores.append(scores.cpu())
        all_scores = torch.cat(all_scores, dim=1)
        for i, qid in enumerate(qids[qi_start:qi_end]):
            s=all_scores[i].float()
            s=s.numpy()
            idx=np.argsort(s)[::-1][:k]
            run[qid]={docids[j]:float(s[j]) for j in idx}
    return run

def encode_to_disk(model, texts, prefix, is_query=False, bs=128, model_path=''):
    tmp_f = prefix+'_embs.bin.tmp'
    final_f = prefix+'_embs.bin'
    lens=[]
    dim=None

    with open(tmp_f, 'wb') as f:
        for i in tqdm(range(0,len(texts),bs), desc='encoding to disk'):
            batch = texts[i:i+bs]
            embs = model.encode(batch, is_query=is_query, batch_size=len(batch))
            for e in embs:
                arr = e.astype(np.float16)
                if dim is None:
                    dim=arr.shape[1]
                f.write(arr.tobytes())
                lens.append(arr.shape[0])

    os.rename(tmp_f, final_f)
    lens = np.array(lens,dtype=np.int32)
    np.save(prefix+'_lens.npy', lens)

    meta = {'n_docs': len(lens), 'dim': dim, 'total_tokens': int(lens.sum()),
            'model_path': model_path}
    with open(prefix+'_meta.json','w') as f:
        json.dump(meta, f)

    total=int(lens.sum())
    emb_mm = np.memmap(final_f, dtype=np.float16, mode='r', shape=(total,dim))
    return emb_mm,lens

def load_disk_cache(prefix):
    meta_f = prefix+'_meta.json'
    if not os.path.exists(meta_f):
        return None,None,None
    with open(meta_f) as f:
        meta = json.load(f)
    lens = np.load(prefix+'_lens.npy')
    if len(lens) != meta['n_docs']:
        return None,None,None
    emb_mm = np.memmap(prefix+'_embs.bin', dtype=np.float16, mode='r',
                       shape=(meta['total_tokens'],meta['dim']))
    return emb_mm,lens,meta

def clear_disk_cache(prefix):
    for ext in ['_embs.bin','_embs.bin.tmp','_lens.npy','_meta.json']:
        p = prefix+ext
        if os.path.exists(p):
            os.remove(p)

def retrieve_bf_disk(q_embs, emb_mm, lens, docids, qids, k=100, q_chunk=20, p_chunk=512):
    offsets = np.zeros(len(lens)+1,dtype=np.int64)
    np.cumsum(lens, out=offsets[1:])
    dim=emb_mm.shape[1]
    n_docs=len(lens)

    run={}
    for qi_start in tqdm(range(0,len(qids),q_chunk), desc='colbert retrieve'):
        qi_end=min(qi_start+q_chunk, len(qids))
        q_batch=q_embs[qi_start:qi_end].cuda()
        all_scores=[]

        for pi_start in range(0, n_docs, p_chunk):
            pi_end=min(pi_start+p_chunk,n_docs)
            chunk_lens = lens[pi_start:pi_end]
            mx=int(chunk_lens.max())
            n = pi_end-pi_start

            p_batch = torch.zeros(n,mx,dim,dtype=torch.float16)
            for j in range(n):
                di=pi_start+j
                start=int(offsets[di])
                ln = int(lens[di])
                p_batch[j,:ln] = torch.from_numpy(np.array(emb_mm[start:start+ln]))

            p_batch=p_batch.cuda()
            sim=torch.einsum('iqd,jpd->ijqp', q_batch, p_batch)
            pad_mask = (p_batch.abs().sum(dim=-1)==0)
            sim.masked_fill_(pad_mask[None,:,None,:], float('-inf'))
            max_sim=sim.max(dim=-1).values
            scores=max_sim.sum(dim=-1)
            all_scores.append(scores.cpu())
            del p_batch

        all_scores = torch.cat(all_scores, dim=1)
        for i,qid in enumerate(qids[qi_start:qi_end]):
            s=all_scores[i].float().numpy()
            idx=np.argsort(s)[::-1][:k]
            run[qid]={docids[j]:float(s[j]) for j in idx}

    return run
