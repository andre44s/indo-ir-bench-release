# indo-ir-bench

eval code for the paper. 14 off-the-shelf retrieval setups (bm25 stemmed/de-stemmed, dense, sparse, late interaction, 4 commercial embedding apis) on miracl-id + mr-tydi-id full corpus, queries sliced by morphological mismatch.

## setup

the bundled env is linux x86_64 only. build it:

```bash
ENV=./env bash setup/setup_env.sh
```

python 3.11 + openjdk 21 (bm25 runs on pyserini/lucene so java is not optional) + everything in setup/requirements.txt.

then data + models (revisions pinned, idempotent, safe to re-run):

```bash
env/bin/python setup/download_datasets.py
env/bin/python setup/download_base_models.py
env/bin/python setup/verify.py
```

## run the panel

```bash
./baseline_eval.sh                                            # every open setup + fertility, both benchmarks
./baseline_eval.sh --models bm25,bge_m3_dense --benchmarks miracl
./baseline_eval.sh --force                                    # ignore cached results, recompute
```

for a single setup copy its exact flags from eval/run_all.py, that file is the source of truth. bm25 needs JAVA_HOME or it dies:

```bash
JAVA_HOME="$PWD/env/lib/jvm" env/bin/python eval/eval_bm25.py --benchmark miracl            # stemmed
JAVA_HOME="$PWD/env/lib/jvm" env/bin/python eval/eval_bm25.py --benchmark miracl --no_stem  # de-stemmed control
```

commercial apis cost real money so they are gated. keys go in .env (see .env.example). without --confirm_cost it only prints the cost estimate and does nothing:

```bash
env/bin/python eval/eval_proprietary.py --provider openai --model text-embedding-3-large --benchmark miracl
env/bin/python eval/eval_proprietary.py --provider openai --model text-embedding-3-large --benchmark miracl --confirm_cost
```

embeddings cache under eval/cache/proprietary/ so retrieval reruns are free after the first pass.

results land in eval/results/<model>_<benchmark>.json with overall, per-slice, and per-query ndcg@10.

## stats

all of these read the cached per-query scores, no retrieval, fast on cpu:

```bash
env/bin/python eval/paired_bootstrap.py --benchmark miracl        # neural vs de-stemmed control, paired bootstrap
env/bin/python eval/paired_bootstrap.py --overall_stemming        # corpus-level stemming effect
env/bin/python eval/paired_bootstrap.py --stemmer_localization    # stemmed vs de-stemmed H-L diff-in-diff
env/bin/python eval/boundary_analysis.py --benchmark miracl       # holm-corrected subset tests (circumfix, short)
env/bin/python eval/fertility_analysis.py                         # subword fertility per tokenizer family + slice
env/bin/python eval/subword_overlap.py                            # does the shared root survive tokenization
env/bin/python eval/stemmer_sensitivity.py                        # re-derive slices with simplemma, robustness check
```

## layout

- eval/: one eval script per retrieval family + the analysis scripts above
- src/: dataset loaders with pinned revisions (data.py), the mismatch slicer (morph.py), disk-backed maxsim for colbert (encode.py)
- setup/: env + data scripts

per-query caches are not in this snapshot, everything regenerates from the steps above. MIT license.
