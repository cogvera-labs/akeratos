# Mid-training and post-training

These commands take Billet or its twin, trained by [Reproduce Billet and its twin](reproduce.md), through mid-training, fine-tuning, the weight blend and chat, and score each stage. The models are P, the run's final checkpoint; M, the mid-trained model; C, the chat model; and W, the blend of M and C. The analysis plan for the training stages says what each stage is for, how its choices are made and how its scores are read. It is not part of the public repository yet: it is published with the chat models.

The commands are written for the twin. For Billet, read `~/mf-runs/billet` for `~/mf-runs/billet-twin` and `-billet` for `-twin` in the stages' folders. Both arms hold out the validation split cut from the twin's run.

## What you need

- Billet's or the twin's run folder, the store `~/mf-data/9545f2d205efd574` and its data environment `~/.venvs/mf-data`, from `reproduce.md`.
- The chat store `~/mf-sft/sft-2b9c4d1ad3fbd87d`: 71,181 training conversations and 714 held-out ones in the chat format, each answer's tokens marked for the loss. It holds conversations from `OpenAssistant/oasst2`, written by people, and Qwen3-32B's and gpt-oss-120b's answers from `allenai/Dolci-DPO-Model-Response-Pool`; its `manifest.json` names each source's commit. [`scripts/data/prepare_chat.py`](../scripts/data/prepare_chat.py) builds it from those commits in the data environment:

  ```sh
  ~/.venvs/mf-data/bin/python -I -B scripts/data/prepare_chat.py check --out ~/mf-sft
  ~/.venvs/mf-data/bin/python -I -B scripts/data/prepare_chat.py fetch --out ~/mf-sft --confirm-pins OpenAssistant/oasst2=179dd21fc55192153d94adb0e0ce8f69e222bf75 allenai/Dolci-DPO-Model-Response-Pool=0337e3ae3fe55b47bf5aab317124c921b531fd54 HuggingFaceTB/SmolLM2-135M=93efa2f097d58c2a74874c7e644dbc9b0cee75a2 --allow-unsafe-file qwen3-no_reasoning-32b/data.parquet --allow-unsafe-file gpt-120b/data.parquet
  ~/.venvs/mf-data/bin/python -I -B scripts/data/prepare_chat.py collect --out ~/mf-sft
  curl -fL --create-dirs -o ~/mf-decontam/sft.decontam.json https://github.com/cogvera-labs/akeratos/releases/download/v0.1.0/sft.decontam.json
  ~/.venvs/mf-data/bin/python -I -B scripts/data/prepare_chat.py prepare --out ~/mf-sft --text ~/mf-sft/sft-text/2f7d3d1c06eb0e18 --decontam ~/mf-decontam/sft.decontam.json
  ~/.venvs/mf-data/bin/python -I -B scripts/data/prepare_chat.py verify --out ~/mf-sft --store ~/mf-sft/sft-167427e31da672ed
  mv ~/mf-sft/sft-167427e31da672ed ~/mf-sft/sft-2b9c4d1ad3fbd87d
  ```

  - `check` prints each source's live commit and writes nothing; `fetch` takes the store's commits, as written.
  - `fetch` downloads 8.8 GB and checks each file's size and hash. The Hub had not scanned the pool's two files on 2026-10-21, and the two `--allow-unsafe-file` flags allow them by name. The text set's name hashes the flags, so pass them even if the Hub has scanned the files since.
  - `collect` keeps only text under a permissive licence, written by people or by a model released under Apache-2.0 or MIT: OASST2's top-ranked English conversations, then the pool's answers to English WildChat prompts, one a prompt, until 30M training tokens. It writes `~/mf-sft/sft-text/2f7d3d1c06eb0e18`, in about 30 minutes on one core, and peaks at 38 GB of memory.
  - `sft.decontam.json`, an asset of the v0.1.0 release with SHA-256 `454d287e5bfca106…`, lists the 8,780 conversations that share 13 consecutive token ids with the store's training split or with an item of HellaSwag, ARC-Easy, PIQA, WinoGrande or LAMBADA. `prepare` leaves them out.
  - `prepare` writes `~/mf-sft/sft-167427e31da672ed` in half a minute. A store's name hashes its drop list's bytes: the run's copy of the list named the data store by its absolute path, where the release's copy writes `~/mf-data/9545f2d205efd574`. So the run's store is `sft-2b9c4d1ad3fbd87d`, the name `m1.json` and the commands below use. The two hold the same files but for `manifest.json`, and the last line gives yours that name. A set made from it (section 4) records your store's fingerprint, not the run's.
  - `verify` re-hashes every file and re-checks every document's format and provenance.
- The scoring environment: the package's `eval` and `ifeval` extras, which hold lm-evaluation-harness 0.4.13 and IFEval's checker. Installing `ifeval` builds `langdetect` from source.

  ```sh
  uv sync --frozen --extra eval --extra ifeval
  ```

- The evaluation data of section 8's first two blocks. The fine-tuning set's checks in section 4 read it.
- About 9.8 GB of downloads: 8.8 GB for the chat store, 0.93 GB of mid-training text, 14 MB of task items and 16 MB of lm-evaluation-harness's task data.

## Time and memory

On the M4 Max (48 GB), on the code the forks ran, before two training speedups:

| Command | The twin | Billet |
|---|---|---|
| `bake midtrain`, 4,883 steps | 15.38 s a step (median), 20.8 h of steps, 12.35 GiB peak | 16.31 s a step, 22.1 h, 24.14 GiB |
| `bake evaluate` on the held-out split | 17 min | 35 min |
| The eleven tasks | 20 min | 40 min |

With both speedups, three minutes of each arm's fork ran about 3.5% faster, with 2.2 GiB less peak memory.

The fine-tuning set's build took 10 minutes. C's 479 updates took 1.97 h of steps at 11.4 GiB peak for the twin and 1.99 h at 22.6 GiB for Billet. In table C (section 8) an answer runs to at most 1,280 tokens, about 5 s.

## 1. The mid-training text and the mix

[`scripts/data/prepare_mix.py`](../scripts/data/prepare_mix.py) builds the mix's four extra components in the data environment, as `prepare_store.py` builds the store:

```sh
~/.venvs/mf-data/bin/python -I -B scripts/data/prepare_mix.py check --out ~/mf-mix
~/.venvs/mf-data/bin/python -I -B scripts/data/prepare_mix.py fetch --out ~/mf-mix --confirm-pins aqua_rat=33301c6a050c96af81f63cad5562cb5363e88971 cosmos_qa=28d9d5e2aae025e73e11177891a88dba51190013 cosmos_qa-parquet=ed50fe83db62b355759053b1cd5eef344ee371e0 gutenberg=3cdf6879c807f4e4e063f2ceb23bc268d8c29ab7 libretexts=70388bca52b4a93515e14b1d56618fd7944988fd oercommons=506b6159dadcbc0dc67611cea024eedb04232fb2 pressbooks=1a1d3b50d77f834370f8eb4c0d174668dd1676bb qasc=a34ba204eb9a33b919c10cc08f4f1c8dae5ec070
~/.venvs/mf-data/bin/python -I -B scripts/data/prepare_mix.py prepare --out ~/mf-mix --store ~/mf-data/9545f2d205efd574 --confirm-pins aqua_rat=33301c6a050c96af81f63cad5562cb5363e88971 cosmos_qa=28d9d5e2aae025e73e11177891a88dba51190013 cosmos_qa-parquet=ed50fe83db62b355759053b1cd5eef344ee371e0 gutenberg=3cdf6879c807f4e4e063f2ceb23bc268d8c29ab7 libretexts=70388bca52b4a93515e14b1d56618fd7944988fd oercommons=506b6159dadcbc0dc67611cea024eedb04232fb2 pressbooks=1a1d3b50d77f834370f8eb4c0d174668dd1676bb qasc=a34ba204eb9a33b919c10cc08f4f1c8dae5ec070
~/.venvs/mf-data/bin/python -I -B scripts/data/prepare_mix.py verify --out ~/mf-mix
```

- `check` prints each repository's live commit, licence tag, scan flags and the files `fetch` reads, and writes nothing.
- `fetch` downloads seven sets at their pins and checks each file's size and hash. It stops before downloading anything at a file the Hub's scanner has not cleared; on 2026-11-25 that was Cosmos QA's parquet, allowed by name with `--allow-unsafe-file default/train/0000.parquet`.
- `prepare` tokenises offline, with the store's own tokenizer, and writes four components: `stories-705cbb4222c1c12a`, `textbooks-0e86735a5a735a9c`, `maths-ebb89a910f6723c6` and `questions-bc5aeb8edb83645b`. A folder's name is a hash of its inputs and of the script, so the same inputs give the same names. A text the tokenizer cannot hold byte for byte is dropped and counted.
- `verify` re-hashes every component and re-reads every split.

[`docs/research/stages/m1.json`](research/stages/m1.json) is the mix both arms forked on: the run's unread text, the four components and the chat store's training split. Of the pool, stories take 0.0902, textbooks 0.0444, maths 0.0245, questions 0.00816 and the chat store 0.0347; the text takes the rest. Its SHA-256 is `f6dd3a3473934a4d…`.

## 2. The validation split

```sh
uv run --frozen --no-sync python -m akeratos.train.valid --from ~/mf-runs/billet-twin --data ~/mf-data/9545f2d205efd574/train --out ~/mf-valid/twin-7314
```

- It opens the run's pinned checkpoint, step 19,532, rebuilds the run's packer there and writes the last 7,314 documents (`--docs`) of the epoch's unread order as a split, with its record `valid.json`. It took 3.5 s.
- The documents' SHA-256 is `00590e46b1fd22c8ca3e36c50f7a6b85fb6d04abbd6aa7a0113ad38f139524a3`. A cut from Billet's run gives the same documents.
- `--rows`, `--seq-len` and `--buffer` must be the run's; they default to Billet's and the twin's (2, 2,048 and 1,000). It refuses a run whose newest checkpoint has read into the cut. Exit 78 is a refusal and 22 data that breaks the store's format.
- Choices are read on this split, never on the held-out split.

## 3. Mid-training

```sh
uv run --frozen --no-sync bake midtrain --from ~/mf-runs/billet-twin --mix docs/research/stages/m1.json --out ~/mf-runs/stages/m1-twin --decay-steps 4883 --hold-out ~/mf-valid/twin-7314 --guard
```

- It forks the run at its pinned checkpoint, with its weights, optimiser state, weight average and table, and decays for 4,883 steps to step 24,415, as long as the run's own decay. Without `--decay-steps` the decay is 20% of the pinned step.
- `--hold-out` leaves the validation split's documents out of the pool.
- It writes only to `--out`: `fork.json` (the pin, the decay, the batch shape, the mix with each split's manifest SHA-256, and the hold-out's documents SHA-256), `run.json`, `metrics.jsonl` and a checkpoint every 240 steps, keeping 2.
- The same command resumes from the newest checkpoint; another flag, pin or split is refused with exit 78. `--minutes M` stops after M minutes and saves, with exit 3.
- `--cache-limit-gb` caps MLX's buffer cache at 3.81 GiB by default. `--attn-path` and `--loss-path` override the run's attention and loss paths; the forks here kept their runs' `banded` and `unchunked`.
- The plan reads the twin's price, M's held-out bits per byte minus P's, before Billet forks (section 9). A fork that costs more than 0.00432 halves the mix's shares, by the plan's rule.

## 4. The fine-tuning set

```sh
uv run --frozen --no-sync python -m akeratos.post.instruct --data ~/mf-sft/sft-2b9c4d1ad3fbd87d/train --tokenizer ~/mf-data/9545f2d205efd574/tokenizer/tokenizer.json --rows 5750 --seed 0 --refused docs/research/stages/finetune-set-refused.json --out ~/mf-sft/sft-e4443284cd2d31c2
NLTK_DATA=~/mf-harness/nltk_data uv run --frozen --no-sync python -I -B tests/hardware/ifeval_rows.py --split ~/mf-sft/sft-e4443284cd2d31c2/train --tokenizer ~/mf-data/9545f2d205efd574/tokenizer/tokenizer.json
uv run --frozen --no-sync python -m akeratos.data.decontam --store ~/mf-sft/sft-e4443284cd2d31c2 --items ~/mf-decontam/2b88132636d0bafe/items/*.items.jsonl --out ~/mf-decontam/finetune-set
```

- `akeratos.post.instruct` copies the chat store's training split and adds 5,750 instruction rows, 250 for each of 23 forms: a conversation of one request and one answer, with an instruction sentence added to the request and the answer kept or changed mechanically to meet it. A program makes and checks every row. The same inputs give the same bytes: the store the plan names, fingerprint `e4443284cd2d31c2…`.
- `--refused` leaves out the one row IFEval's checker refused in a first build, and its form takes the next conversation. The tokenizer must be the one the chat store's manifest records.
- `tests/hardware/ifeval_rows.py` runs IFEval's own checker on every row, in the scoring environment with NLTK's `punkt_tab` from section 8. It exits 0 when every row passes and every sentence is far enough from IFEval's wording or is named, left out or kept, in `instruction-sentences-left-out.json`. `--write-refused FILE` writes the rows it refuses, for `--refused`. The checker's language detector draws at random; this file seeds it with 0.
- `akeratos.data.decontam` scans the set for the eleven tasks' 13-grams. It drops one CommonsenseQA item and ten MMLU items, the chat store's own drops, so W is scored on the items P and M are.

## 5. Fine-tuning

First the rate, on the twin alone: three short fine-tunes at 0.1, 0.3 and 1.0 times the pre-training peak rate, each read on the even half of the held-out conversations.

```sh
uv run --frozen --no-sync bake finetune --base ~/mf-runs/stages/m1-twin --data ~/mf-sft/sft-e4443284cd2d31c2/train --heldout ~/mf-sft/sft-2b9c4d1ad3fbd87d/heldout --tokens 10000000 --epochs 2 --rate 0.1 --out ~/mf-runs/stages/c-rate-01 --guard
uv run --frozen --no-sync bake finetune --base ~/mf-runs/stages/m1-twin --data ~/mf-sft/sft-e4443284cd2d31c2/train --heldout ~/mf-sft/sft-2b9c4d1ad3fbd87d/heldout --tokens 10000000 --epochs 2 --rate 0.3 --out ~/mf-runs/stages/c-rate-03 --guard
uv run --frozen --no-sync bake finetune --base ~/mf-runs/stages/m1-twin --data ~/mf-sft/sft-e4443284cd2d31c2/train --heldout ~/mf-sft/sft-2b9c4d1ad3fbd87d/heldout --tokens 10000000 --epochs 2 --rate 1.0 --out ~/mf-runs/stages/c-rate-10 --guard
uv run --frozen --no-sync python -m akeratos.post.answers --ckpt ~/mf-runs/stages/c-rate-01 --heldout ~/mf-sft/sft-2b9c4d1ad3fbd87d/heldout --half even --out ~/mf-runs/stages/c-rate-01/answers-even.json
```

Read `c-rate-03` and `c-rate-10` the same way. The rate chosen is the smallest whose answer loss is at most 1.01 times the lowest. Then each arm's chat model, C, at that rate in place of `RATE`:

```sh
uv run --frozen --no-sync bake finetune --base ~/mf-runs/stages/m1-twin --data ~/mf-sft/sft-e4443284cd2d31c2/train --heldout ~/mf-sft/sft-2b9c4d1ad3fbd87d/heldout --tokens 62783488 --epochs 2 --rate RATE --out ~/mf-runs/stages/c-twin --guard
```

- `--base` takes a run folder's newest checkpoint, raw weights by default (`--weights`). The table stays frozen; the dense weights train, with the loss on answer tokens and the chat markers, ids 1 and 2, unmasked.
- An update is 2 rows of 2,048 tokens, 32 accumulated: 131,072 tokens. 10M tokens is 77 updates, 19 minutes of steps on the twin at 11.4 GiB peak; 62,783,488 is 479, which two passes of the set fill. `--epochs 2` opens the second pass. A budget the data cannot feed is refused before the run folder is made.
- `--sweep 0.1,0.3,1.0` runs the three in one command and writes `sweep.json`, whose pick takes the lowest loss alone, not the rule above.
- The run's `post` record, in `run.json` and every checkpoint, names the split it read by its documents' SHA-256, `b6e0d0e9d817739a27cfc7af16363d44ab8a051ed43a34d0c228e7067cf3d416` for this set; a split whose manifest states none is refused. It saves every 50 steps and keeps 1 checkpoint. The same command resumes, and a resume with another base, split or setting is refused.
- With `--heldout` the end writes `assistant_loss.json` over all 714 held-out conversations. The plan reads the halves from `akeratos.post.answers` instead, in float32 by default: the even half to choose, the odd half to report.

## 6. The blend

The blend W is (1 − α)·M + α·C on the dense weights. α is chosen on the twin: blends at 0.5, 0.75, 0.875 and 1, each read on the validation split beside M.

```sh
uv run --frozen --no-sync bake evaluate --ckpt ~/mf-runs/stages/m1-twin --data ~/mf-valid/twin-7314 --compute-dtype float32 --mask base --out ~/mf-runs/stages/m1-twin/valid.json
uv run --frozen --no-sync python -m akeratos.post.blend --base ~/mf-runs/stages/m1-twin/ckpt-00024415 --chat ~/mf-runs/stages/c-twin --alpha 0.5 --out ~/mf-runs/stages/w-twin-050
uv run --frozen --no-sync bake evaluate --ckpt ~/mf-runs/stages/w-twin-050 --data ~/mf-valid/twin-7314 --compute-dtype float32 --mask base --out ~/mf-runs/stages/w-twin-050/valid.json
```

Make and read the other three the same way. α is the largest whose blend costs at most 0.00864 bits per byte against M on the raw weights, and 0.5 if none does. Then each arm's W at that α:

```sh
uv run --frozen --no-sync python -m akeratos.post.blend --base ~/mf-runs/stages/m1-twin/ckpt-00024415 --chat ~/mf-runs/stages/c-twin --alpha ALPHA --out ~/mf-runs/stages/w-twin
```

- `--base` is the checkpoint the fine-tune started from, as C's `post` record names it by its absolute path; any other is refused, as is a fine-tune made from an export.
- `--out` holds `blend.json` and one checkpoint, `ckpt-<C's step>`, whose table, for Billet, is a link to C's checkpoint's. The blend stops opening if C's checkpoint is moved or deleted.
- α = 0 gives M's weights and α = 1 C's, byte for byte.

## 7. Chat

```sh
uv run --frozen --no-sync bake chat ~/mf-runs/stages/w-twin --tokenizer ~/mf-data/9545f2d205efd574/tokenizer/tokenizer.json
uv run --frozen --no-sync bake chat ~/mf-runs/stages/w-twin --tokenizer ~/mf-data/9545f2d205efd574/tokenizer/tokenizer.json --prompt "What is the capital of France?" --temperature 0
```

- The first holds a conversation: an empty line ends it and `/reset` starts a new one. The second prints one answer and exits.
- It samples at temperature 0.7 and top-p 0.9 with seed 0, up to 512 new tokens; `--temperature 0` is greedy. When the conversation and room for the answer (`--max-tokens`) pass the 2,048-token context, the oldest exchange is dropped, with a note on stderr.
- It takes a run folder, a checkpoint or a blend with `--tokenizer`, or a release folder without it. `bake export` makes a blend's release folder from its checkpoint, as for the starter in `reproduce.md`, with `blend.json` as its log.

## 8. Score

The eleven tasks' set and its items for the 13-gram scan, in the data environment:

```sh
~/.venvs/mf-data/bin/python -I -B scripts/data/prepare_evals.py check --out ~/mf-evals --accept-licence hellaswag=none --accept-licence piqa=none --accept-licence winogrande=none --accept-licence openbookqa=unknown --accept-licence social_iqa=none --accept-licence boolq=other
~/.venvs/mf-data/bin/python -I -B scripts/data/prepare_evals.py fetch --out ~/mf-evals --confirm-pins arc_challenge=210d026faf9955653af8916fad021475a3f00453 arc_easy=210d026faf9955653af8916fad021475a3f00453 boolq=3de24cf8022e94f4ee4b9d55a6f539891524d646 commonsense_qa=94630fe30dad47192a8546eb75f094926d47e155 hellaswag=218ec52e09a7e7462a5400043bb9a69a41d06b76 lambada_openai=900124bf3b8235c6daf21033af9948b3f07346c4 mmlu_continuation=c30699e8356da336a370243923dbaf21066bb9fe openbookqa=388097ea7776314e93a529163e0fea805b8a6454 piqa=142f6d7367fd9877f0fb3b5734ea6a545f54cdd1 social_iqa=54c6a1f8cb6daf4f5abf24a601852612fb35eb25 winogrande=01e74176c63542e6b0bcb004dcdea22d94fb67b5 --accept-licence hellaswag=none --accept-licence piqa=none --accept-licence winogrande=none --accept-licence openbookqa=unknown --accept-licence social_iqa=none --accept-licence boolq=other
~/.venvs/mf-data/bin/python -I -B scripts/data/prepare_evals.py prepare --out ~/mf-evals --confirm-pins arc_challenge=210d026faf9955653af8916fad021475a3f00453 arc_easy=210d026faf9955653af8916fad021475a3f00453 boolq=3de24cf8022e94f4ee4b9d55a6f539891524d646 commonsense_qa=94630fe30dad47192a8546eb75f094926d47e155 hellaswag=218ec52e09a7e7462a5400043bb9a69a41d06b76 lambada_openai=900124bf3b8235c6daf21033af9948b3f07346c4 mmlu_continuation=c30699e8356da336a370243923dbaf21066bb9fe openbookqa=388097ea7776314e93a529163e0fea805b8a6454 piqa=142f6d7367fd9877f0fb3b5734ea6a545f54cdd1 social_iqa=54c6a1f8cb6daf4f5abf24a601852612fb35eb25 winogrande=01e74176c63542e6b0bcb004dcdea22d94fb67b5
~/.venvs/mf-data/bin/python -I -B scripts/data/prepare_evals.py verify --set ~/mf-evals/2b88132636d0bafe
~/.venvs/mf-data/bin/python -I -B scripts/data/decontam_items.py --store ~/mf-data/9545f2d205efd574 --tasks ~/mf-evals/2b88132636d0bafe/*.jsonl --out ~/mf-decontam/2b88132636d0bafe/items
```

- `prepare` writes the set `2b88132636d0bafe`, the eleven tasks in lm-evaluation-harness v0.4.13's zero-shot forms. The six `--accept-licence` flags accept by name a set whose Hub tag is missing or vague. The set's `manifest.json` names the commit `prepare` ran from, and section 9 accepts only the manifest made on 2026-11-25, whose SHA-256 is `SET_MANIFEST` in `stages.py`. A set prepared from any other commit, the public repository's included, holds the same items and is refused there.

Then scan the six training sets (the store, the four components and the chat store) for every task, into one folder of drop lists each. For the store, the drop lists of HellaSwag, ARC-Easy, PIQA, WinoGrande and LAMBADA are the five records in [`results/decontamination`](../results/decontamination), byte for byte, so it needs a scan of the other six tasks only:

```sh
D=~/mf-decontam/2b88132636d0bafe
caffeinate -dimsu uv run --frozen --no-sync python -m akeratos.data.decontam --store ~/mf-data/9545f2d205efd574 --items $D/items/{arc_challenge,openbookqa,social_iqa,boolq,commonsense_qa,mmlu_continuation}.items.jsonl --out $D/store-six
mkdir $D/store && cp results/decontamination/*.decontam.json $D/store-six/*.decontam.json $D/store/ && (cd $D/store && shasum -a 256 *.decontam.json > SHA256SUMS)
for c in ~/mf-mix/{stories,textbooks,maths,questions}-*; do uv run --frozen --no-sync python -m akeratos.data.decontam --store $c --items $D/items/*.items.jsonl --out $D/$(basename $c); done
uv run --frozen --no-sync python -m akeratos.data.decontam --store ~/mf-sft/sft-2b9c4d1ad3fbd87d --items $D/items/*.items.jsonl --out $D/chat
```

lm-evaluation-harness's task data, at pins, and NLTK's `punkt_tab`; `make` runs in the scoring environment:

```sh
~/.venvs/mf-data/bin/python -I -B scripts/data/prepare_harness.py check --out ~/mf-harness
~/.venvs/mf-data/bin/python -I -B scripts/data/prepare_harness.py fetch --out ~/mf-harness --confirm-pins piqa=142f6d7367fd9877f0fb3b5734ea6a545f54cdd1 ai2_arc=210d026faf9955653af8916fad021475a3f00453 winogrande=01e74176c63542e6b0bcb004dcdea22d94fb67b5 lambada_openai=900124bf3b8235c6daf21033af9948b3f07346c4 instruction_following_eval=5a5661c2a35488308556cf4453dc074d1eba91a0 ifeval=966cd89545d6b6acfd7638bc708b98261ca58e84 gsm8k=740312add88f781978c0658806c59bc2815b9866 punkt_tab=e57f64187974277726a3417ca6f181ec5403676c717672eef6a748a7b20e0106 --accept-licence piqa=none --accept-licence winogrande=none --accept-licence punkt_tab=none
uv run --frozen --no-sync python -I -B scripts/data/prepare_harness.py make --out ~/mf-harness
~/.venvs/mf-data/bin/python -I -B scripts/data/prepare_harness.py verify --out ~/mf-harness
```

- `fetch` holds every file to its size and hash. Offline, the `datasets` library reads only its own prepared cache, so `make` builds that cache from the fetched files under each pinned commit and holds its rows to the files. `verify` refuses any prepared folder its record does not name.

The readouts, for each arm: held-out text at P, M, C and W; the eleven tasks at P, M and W; the answer loss on the odd half at C and W.

```sh
uv run --frozen --no-sync bake evaluate --ckpt ~/mf-runs/billet-twin --data ~/mf-data/9545f2d205efd574/heldout --compute-dtype float32 --mask base --records ~/mf-runs/stages/p-twin/heldout-records --out ~/mf-runs/stages/p-twin/heldout.json
uv run --frozen --no-sync bake evaluate --ckpt ~/mf-runs/stages/m1-twin --data ~/mf-data/9545f2d205efd574/heldout --compute-dtype float32 --mask base --records ~/mf-runs/stages/m1-twin/heldout-records --out ~/mf-runs/stages/m1-twin/heldout.json
uv run --frozen --no-sync python -m akeratos.eval.mc --ckpt ~/mf-runs/stages/m1-twin --set ~/mf-evals/2b88132636d0bafe --store ~/mf-data/9545f2d205efd574 --decontam ~/mf-decontam/2b88132636d0bafe/store ~/mf-decontam/2b88132636d0bafe/stories-705cbb4222c1c12a ~/mf-decontam/2b88132636d0bafe/textbooks-0e86735a5a735a9c ~/mf-decontam/2b88132636d0bafe/maths-ebb89a910f6723c6 ~/mf-decontam/2b88132636d0bafe/questions-bc5aeb8edb83645b ~/mf-decontam/2b88132636d0bafe/chat --mask base --compute-dtype float32 --samples ~/mf-runs/stages/m1-twin/mc11-samples.jsonl --out ~/mf-runs/stages/m1-twin/mc11.json
uv run --frozen --no-sync python -m akeratos.post.answers --ckpt ~/mf-runs/stages/c-twin --heldout ~/mf-sft/sft-2b9c4d1ad3fbd87d/heldout --half odd --out ~/mf-runs/stages/c-twin/answers-odd.json
```

- `--mask base` also masks ids 1 to 16, so a model that learned the chat markers is read as its parent is.
- Billet is scored with the table on and off, which doubles its times.
- `akeratos.eval.mc` takes the store's drop lists first, then one folder for each other set, and leaves out the union: every model is scored on the items all six scans keep.

The published tables, by `bake score`: table A on P and M, table C on C and W.

```sh
export HF_HOME=~/mf-harness/hf HF_DATASETS_CACHE=~/mf-harness/hf/datasets NLTK_DATA=~/mf-harness/nltk_data HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
uv run --frozen --no-sync bake score ~/mf-runs/stages/m1-twin --tokenizer ~/mf-data/9545f2d205efd574/tokenizer/tokenizer.json --tasks piqa arc_easy winogrande lambada_openai arc_challenge --out ~/mf-runs/stages/m1-twin/score-a
uv run --frozen --no-sync bake score ~/mf-runs/stages/w-twin --tokenizer ~/mf-data/9545f2d205efd574/tokenizer/tokenizer.json --tasks leaderboard_ifeval --chat-template --out ~/mf-runs/stages/w-twin/score-c
```

- It scores the raw weights on every item of each task, through the project's scorer inside lm-evaluation-harness. `--chat-template` lays each prompt out in the training format.
- Without `--online` it refuses to run unless both offline variables are set, and it refuses an NLTK download. `--out` must be a new or empty folder; it holds `results.json`, one `samples_<task>.jsonl` a task and `run.json`.
- IFEval's checker draws its language detector at random, unseeded, so each table-C score holds one draw.
- No command makes table B, the SmolLM2 cards' columns under lighteval.

## 9. Compare the two arms

```sh
uv run --frozen --no-sync python -I scripts/analysis/stages.py --inputs ~/mf-runs/stages/inputs.json --set ~/mf-evals/2b88132636d0bafe --split ~/mf-data/9545f2d205efd574/heldout --out ~/mf-runs/stages/report.json
```

- `inputs.json` names each arm's records at each stage, as [the script's docstring](../scripts/analysis/stages.py) lays out. A stage whose records are not given is reported as not run, so P's and M's held-out records of one arm give that arm's price alone.
- It computes the plan's readouts: Δ_M, Billet's M minus the twin's in held-out bits per byte, against the bar of [Billet's analysis plan](analysis-plan.md); the price; the chat stage's costs; the tasks' tests; and the bootstrap intervals. The comparison with other models is not in it.
- It refuses, with exit 2 and before writing anything, a record or a checkpoint that is not what the plan names, and a task set prepared from the public repository (section 8).
