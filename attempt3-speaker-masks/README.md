# Try 3: speaker masks, many voices in one set of weights

Can one model hold 100 distinct speakers if each speaker owns a designed, overlapping subset of its weights?

- **Model:** Qwen3-0.6B, frozen. One shared trainable change Δ on every attention/MLP matrix.
- **Codes:** each matrix is cut into a 32 x 32 grid of blocks. Speaker k's weights are `W0 + mask_k * Δ`.
  - `lines`: 3 parallel lines `beta = s*alpha + c` over GF(32) per speaker (`gf32_masks.py`). Same slope: no shared
    block; different slope: exactly 9 shared blocks; exactly 3 blocks in every output column (balanced MoE-style routing,
    ~9% extra compute for any mix of speakers).
  - `blocks`: 96 random blocks per speaker (same 9.4% density).
  - `lora`: per-speaker LoRA rank 7 (same total storage, ~4.4M parameters per speaker).
- **Data:** ConSpeak (Congressional Record by speaker, 1995-2024, CC0,
  [Harvard Dataverse doi:10.7910/DVN/5BYHIV](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/5BYHIV)).
  Independence = party-unity defection rate from Voteview roll calls 1995-2024 (`defection.py`: on votes where most
  Democrats and most Republicans voted opposite ways, how often the member voted against their own party).
  `select_members.py` picks 200 of the 440 eligible members (enough text, >= 200 unity votes, never switched party):
  the 50 most independent (defection >= 16%) plus 50 at random from each third of the rest, split 100 trained / 100
  held-out balanced on independence x caucus x chamber. Each member's latest speeches are held out (8k tokens, test);
  trained members get 0.4M tokens of the speeches before that, whose last 4k tokens are a validation slice used only to
  choose learning rates.
- **Tests:** loss of every speaker's held-out speeches under every trained speaker's code and under the base model.
  Own code vs other codes (specificity), attribution accuracy (1 in 100 by chance), held-out members (false-alarm
  baseline), whether shared blocks cause crosstalk, and the political tests: the party effect (other-party codes vs
  same-party codes on a member's speeches) should shrink as defection rises; own code vs same-party codes
  (beyond-party specificity) vs defection; and same-state codes as a control for local topics.

## Results (held-out speeches; 95% bootstrap CIs over members; `runs/summary.json`)

| | GF(32) lines | Random blocks | LoRA rank 7 |
|---|---|---|---|
| Own voice vs base model (nats/token) | 0.516 | 0.513 | 0.404 |
| Own vs other members' voices | 0.121 | 0.121 | 0.152 |
| Attribution, top 1 / top 5 of 100 | 90% / 98% | 88% / 97% | 85% / 93% |

- Lines tie random blocks on specificity (paired +0.0002 [-0.0012, +0.0016]); no crosstalk (codes sharing 9 blocks help each
  other no more than codes sharing 0: 0.394 vs 0.398 nats).
- Same-party voices fit slightly better than other-party voices (about 0.002 nats, after removing each voice's overall quality
  measured on held-out members), and this shrinks with independence: Spearman with defection rate -0.25 [-0.38, -0.11]; the 50
  most independent members show none. Holds within each party, for held-out members, and controlling for era.
- Phrase probe (`phrases` in `runs/lines/results.json`): Sanders' voice ranks 2nd of 100 on "millionaires and billionaires".
- One seed; a 0.6B model; voices are tested on fit to speeches, not yet on opinions.

Notes: Bernie Sanders was swapped into training with Frank Lautenberg (same band, caucus and chamber; `swap_member.py`) so there
would be a voice the author could check by ear. `runs/lines_w/` is a retrain of the lines run that saved its weights (not
committed: 0.9 GB, and they generate synthetic speeches under real names). Generated samples in `results.json` are synthetic,
not quotes, and invent facts. Compute: one Runpod A100 80GB, about 4 GPU-hours, about $6.

## Talk to the voices (local only)

`speak.py` loads Qwen3-0.6B plus a trained checkpoint and continues your text in any of the 100 trained members' voices
(the member's mask is merged into the weights once per switch, so generation runs at base-model speed; Apple GPU, CUDA or CPU).

```
python speak.py                                           # interactive: :who sanders, :compare frank,foxx, :list senate, :help
python speak.py --compare sanders,"ron paul",base --prompt "Mr. President, the problem is that the"
```

It needs `runs/lines_w/speakers.pt` (from `masks.py --mode lines`, saved by default; or `--ckpt` / `SPEAKERS_PT`). The weights are
not published. Every output is labelled synthetic: a small model that invents facts, imitating a speaking style. Not quotes.

## Reproduce

Run from this folder.

```
# data (CPU, ~15 min): download ConSpeak's per-member JSON files into <files>, then
python conspeak_census.py <files> census
python defection.py <voteview_dir> census     # Voteview HSall members + H/S104-118 votes CSVs
python select_members.py --census census --voteview <voteview_dir>/members.csv
python prep.py --conspeak <files> --census census --out data
# checks (CPU)
python gf32_masks.py && python check_masks.py
# GPU (one A100 80GB)
pod/setup.sh
pod/pilot.sh                      # learning-rate pilot
pod/main.sh <mask_lr> <lora_lr>   # the three runs + evaluation
python analyze.py runs/lines runs/blocks runs/lora
```

`draw_masks.py` and `draw_gf32.py` make the explanatory figures.
