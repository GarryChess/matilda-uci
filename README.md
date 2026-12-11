# Matilda

[![arXiv](https://img.shields.io/badge/arXiv-2606.25176-b31b1b.svg)](https://arxiv.org/abs/2606.25176)

## [paper](https://arxiv.org/abs/2606.25176)/[code & reproduction](https://github.com/GarryChess/matilda-aaai)/[play Matilda](https://www.garrychess.ai/matilda)/[website](https://garrychess.ai)/[discord](https://discord.com/invite/RtWdaky4f)

> **Accepted to AAAI-27 (main technical track).** Paper:
> [arXiv:2606.25176](https://arxiv.org/abs/2606.25176). Code and reproduction
> for the paper: [GarryChess/matilda-aaai](https://github.com/GarryChess/matilda-aaai).
> Play Matilda at https://www.garrychess.ai/matilda. This engine ships the
> paper's final (camera-ready) model.

<img src="assets/botvinnik_1962.jpg" align="right" width="180" alt="Mikhail Botvinnik, 1962">

Long before brute-force search won, world champion Mikhail Botvinnik
argued that a chess program should work the way a master does: don't examine
every move — build a small candidate set the way a human would, and spend
your calculation only there. He devoted his post-championship career (the
PIONEER project; *Computers, Chess and Long-Range Planning*, 1970) to
formalizing that selective, human-feature-focused search. Hardware went the
other way, and Botvinnik's programme was shelved.

Matilda's architecture is that idea, made practical by learning the human
part instead of hand-coding it. A frozen human-move model (Maia-3) proposes
the up-to-16 moves a human would actually consider in the position — the
candidate set Botvinnik wanted — and the pluggable search controller
decides how to spend engine effort across *only those moves*. Stockfish and
Lc0 plug in today; the `SearchController` API (see
[developer.md](developer.md)) exists precisely so anyone can implement their
own allocation policy — deeper on the moves that look most interesting for a
human, shallower elsewhere. The re-ranker then blends what the engine found
back into the human distribution. It should "just work" with any controller:
that composability, not any single engine, is the point.

Matilda speaks the standard
[UCI](https://www.chessprogramming.org/UCI) protocol, so it plugs into any
chess GUI (CuteChess, Arena, BanksiaGUI, En Croissant) or engine runner that
can talk to Stockfish. The default backend architecture is a frozen [Maia-3](https://github.com/CSSLab/maia3)
(23M) re-ranked by the paper's trained set-transformer, with optional engine
features from any plugged-in search controller (Stockfish, Lc0, or your own). By 
default we use Stockfish, but we encourage developers to make the engine search build 
off of Maia's attention layers to focus on more human-like engine searches and not always 
do max depth searches.

<sub>Photo: Harry Pot / Anefo, Dutch National Archives — licensed
[CC BY-SA 3.0 NL](https://creativecommons.org/licenses/by-sa/3.0/nl/deed.en).</sub>


## What the re-ranker buys over raw Maia-3

Move-prediction improvement (NLL on held-out human blitz games) of the
shipped re-ranker over the frozen Maia-3 prior, by rating band — the AAAI-27
camera-ready results (strict-clean audited benchmark, averaged over 3
training seeds; the shipped checkpoint is seed 0, and the seed spread is at
most a few hundredths of a point below 3000). The code to regenerate every
number is in [GarryChess/matilda-aaai](https://github.com/GarryChess/matilda-aaai):

| Elo band | vs Maia-3 | 95% player-bootstrap CI |
|---|---|---|
| 1000–2500 | +0.1% — no low-Elo collapse; plays as human as Maia-3 does | [0.09, 0.13] |
| 2500–2800 | +1.7% | [1.62, 1.74] |
| 2800–2900 | +4.1% | [3.85, 4.25] |
| 2900–3000 | +4.9% | [4.42, 5.44] |
| 3000+ | +8.8% (16 audited players) | [6.98, 9.63] |

The gains concentrate exactly where a pure human prior runs out of training
examples: the top of the rating pyramid, where the engine features carry
real signal. Below 2500 the re-ranker gets no engine features and leaves
Maia-3's human play intact.

## Install & run

```bash
pip install matilda-uci
matilda-uci --elo 1500
```

That's the whole install: the Maia-3 runtime comes along as the
`maia3-runtime` dependency (the paper's pinned CSSLab/maia3 revision,
republished on PyPI), and everything else is fetched on first run —
the re-ranker checkpoint (`base_3k.pt`, ~6 MB, sha256-verified — the
paper's camera-ready model) from this repo's release assets into `~/.cache/matilda-uci`, and Maia-3's 23M weights
(~88 MB) from HuggingFace. A `git clone` needs no downloads for the
checkpoints at all — they're in `checkpoints/` via git-lfs (`git lfs pull`).

**Checkpoints.** `base_3k.pt` and `style_token_3k.pt` are the AAAI-27
camera-ready models (the final Matilda, canonical seed 0, and the style
transformation trained on top of it). The original preprint models remain
available as `base_3k_v1.pt` / `style_token_3k_v1.pt` (pass them via
`--checkpoint` / `--style-checkpoint`). The demo style vectors in
`demos/style_vectors/` match the current models; their v1 counterparts are
the `*_v1.pt` files.

Matilda drives a search engine and expects one at startup: by default it
finds `stockfish` on your PATH ([install
Stockfish](https://stockfishchess.org/download/); macOS `brew install
stockfish`, Debian/Ubuntu `apt install stockfish`), `--engine-cmd` points at
any other UCI engine, and `--no-engine` opts out (raw human prior — much
weaker at high Elo). The per-move engine time follows the game's time
control: roughly 2s in bullet, 15s in blitz, 30s in rapid, 60s in classical,
always bounded by the remaining clock.

The UCI handshake itself is instant — models load on the first move request.

The legacy backend needs neither: `matilda-uci --backend maia2 --maia-type rapid`.

To use it from a chess GUI, point the "add engine" dialog at the
`matilda-uci` executable — walkthroughs for CuteChess, cutechess-cli, and
En Croissant are in [docs/gui-demo.md](docs/gui-demo.md).


## CLI flags

| Flag | Default | Meaning |
|---|---|---|
| `--backend` | `matilda` | `matilda` (Maia-3 + re-ranker) or `maia2` (legacy) |
| `--elo` | 1500 | Playing strength (the Elo the engine imitates) |
| `--opp-elo` | follows `--elo` | The opponent Elo the model conditions on |
| `--temperature` | 0.0 | 0 = always the most-human move; higher = sample |
| `--seed` | fresh each start | Sampling seed; pass a value to reproduce a run |
| `--device` | `cpu` | matilda: `cpu`/`mps`/`cuda`; maia2: `cpu`/`gpu` |
| `--name` | `Matilda` | Engine name reported to the GUI |
| `--log-level` | `WARNING` | Logging goes to stderr (stdout is the UCI channel) |

Matilda-backend flags:

| Flag | Default | Meaning |
|---|---|---|
| `--checkpoint` | `base_3k.pt` (auto-fetched) | The trained re-ranker weights: a path, or a released name |
| `--tc-base` / `--tc-inc` | 180 / 0 | Time control fed to the model (blitz default) |
| `--no-auto-tc` | off | Don't latch the real TC from the first `go` clocks |
| `--style-checkpoint` | — | Style transformation weights (pairs with `--style-vector`) |
| `--style-vector` | — | A 32-d player embedding to imitate (`demos/fit_style_vector.py`) |
| `--engine-cmd` | `auto` | Search controller; `auto` = stockfish from PATH, or e.g. `lc0 --weights=...` |
| `--no-engine` | off | Play from the raw human prior alone (no search engine) |
| `--engine-depth` / `--engine-nodes` / `--engine-movetime` | 22 / 0 / 0 | Controller search budget; movetime takes the min with the TC-derived cap |
| `--threads` / `--cache-size` | 0 / 4096 | torch threads; prediction-cache entries |
| `--maia3-model` | `23m` | Maia-3 variant (non-23m warns: untrained-against) |

Legacy maia2-backend flag: `--maia-type` (`rapid`/`blitz`) — only valid with
`--backend maia2`.

## UCI options (matilda backend)

Set from any GUI's engine-options dialog: `UCI_LimitStrength`, `UCI_Elo`
(1000–3200), `OpponentElo`, `TimeControlBase`/`TimeControlInc`/`AutoLatchTC`,
`Temperature`, `Checkpoint`, `StyleCheckpoint`/`StyleVector`,
`EngineCmd`/`EngineDepth`/`EngineNodes`/`EngineMovetime`, `Device`,
`Threads`, and `CacheSize`.

The model is rating-conditioned, so `UCI_Elo` maps directly onto playing style
and strength: the engine plays like a human of that rating, including
human-characteristic mistakes. Time control is a real model input — the same
position is played differently at 60+0 than at 900+10 — and is latched
automatically from the clock at the first `go` of each game. The same time
control also sets the search controller's per-move budget (bullet ~2s, blitz
15s, rapid 30s, classical 60s), bounded by the remaining clock and any
`EngineMovetime` / `go movetime`.

## Architecture

```
UciEngine (protocol loop) ──drives──> MovePolicy (swap seam)
                                        ├── MatildaPolicy (default)
                                        │     └── MatildaModel
                                        │           ├── Maia3Wrapper (frozen 23M prior)
                                        │           ├── TXTC re-ranker (base_3k.pt)
                                        │           └── SearchController (optional:
                                        │               Stockfish / Lc0 / custom)
                                        └── MaiaPolicy (Maia-2, legacy)
```

`MovePolicy` is a small protocol and the deliberate extension point. The
`SearchController` protocol is the second seam: any engine that can score up
to 16 candidate moves plugs in, and without one the model degrades gracefully
to the pure human prior. `go infinite` runs on a worker thread and holds
`bestmove` until `stop`, per the UCI spec.

## Real games on lichess: Matilda at full strength vs the AI levels

Played live on lichess.org against the real server-side AI (via the Board
API — `demos/play_on_lichess.py`): Matilda at Elo 3200 with the Stockfish
search controller, 5+2 clock, one game each color per level. (These games
and the local matrix in `demos/games/` were played with the v1 preprint
checkpoint, `base_3k_v1.pt`.)

| Opponent | Games | Score |
|---|---|---|
| lichess level 6 | [win as White, mate](https://lichess.org/UZStPZRC) · [win as Black, mate](https://lichess.org/qzQLv7mU) | 2 – 0 |
| lichess level 7 | [win as White, mate](https://lichess.org/FzmvD0kZ) · [win as Black, mate](https://lichess.org/DZNi54vz) | 2 – 0 |
| lichess level 8 | [draw as White](https://lichess.org/yrGCakOj) · [draw as Black](https://lichess.org/5Zq9shsE) | 1 – 1 |

5/6 against the machine spectrum, all decided over the board (mates and a
193-ply stalemate grind) — checkmating levels 6–7 outright and holding
level 8, essentially full-strength Stockfish, to two draws. For local
engine-vs-engine testing without a lichess account, `demos/play_vs_stockfish.py`
reproduces the same opponents offline; sample PGNs in [demos/games/](demos/games/).

## Demos and docs

- [developer.md](developer.md) — Python API, custom search controllers,
  style personalization, embedding in your own service.
- [CONTRIBUTING.md](CONTRIBUTING.md) — getting your search engine natively
  supported by this repo.
- [docs/gui-demo.md](docs/gui-demo.md) — playing it from CuteChess & co.
- [docs/profiling.md](docs/profiling.md) — inference throughput by game
  phase (~100 predictions/s on an Apple M3 Pro CPU), rliable bootstrap CIs.
- [demos/games/](demos/games/) — the local Elo × level matrix: Matilda
  {1500, 2000, 2800, 3200} vs lichess levels 6–8, two games per cell. The
  scores form the staircase an Elo-conditioned engine should produce
  (0–6 at 1500, 5–1 at 3200); regenerate with `demos/play_vs_stockfish.py`.
- [demos/style_demo.py](demos/style_demo.py) — measure how player-style
  embeddings condition the policy.

## Development

```bash
git lfs install && git lfs pull   # the vendored checkpoints are git-lfs objects
pip install -e ".[dev]"
python -m pytest
python -m ruff check .
PYTHONPATH=src python scripts/verify_checkpoint.py checkpoints  # model parity
```

The test-suite injects fake policies/models/wrappers, so it runs without the
model runtimes or downloads. `scripts/verify_checkpoint.py` proves the ported
model matches the paper implementation bitwise (requires the checkpoints and,
for the parity checks, a clone of the paper repo).

## License

GPL-3.0 — see LICENSE.

## Citation

If you use Matilda in your research, please cite:

```bibtex
@inproceedings{carlson2027matilda,
  title     = {Matilda: Engine-Agnostic Search with Human Policy Guidance},
  author    = {Carlson, Jason},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI-27)},
  year      = {2027},
  note      = {arXiv:2606.25176},
}
```

To cite this UCI engine / its documentation specifically:

```bibtex
@software{matilda_uci_2026,
  title   = {matilda-uci: a human-like UCI chess engine},
  author  = {Carlson, Jason and Hartfield, Justin},
  year    = {2026},
  url     = {https://github.com/GarryChess/matilda-uci},
}
```
