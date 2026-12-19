# Model C: MCMC (chain-based local search) speaker — exploratory

New files only. Nothing in `models.py`, `run_cv.py`, `semantics.py`, `datasets.py`
or the existing `results/` was changed.

| file | what |
|---|---|
| `mcmc_speaker.py` | `AssocGraph` (symmetrised SWOW graph) and `MCMCSpeaker` |
| `run_mcmc.py` | held-out comparison B vs C, signatures → `results/mcmc_explore/` |
| `paired_mcmc.py` | paired bootstrap of the key differences (reads `fits.json`) |
| `report_mcmc.py` | plots + `summary.json` |
| `mcmc_traces.py` | prints simulated candidate sequences, B vs C, on a board |

```bash
python run_mcmc.py --quick      # ~25 min on 4 cores
python report_mcmc.py
python paired_mcmc.py           # ~2 min
python mcmc_traces.py --targets moon dragon --assassin war
```

## The model

Same utility U(c) and same memory q(c | T) as Model B (`seed_mode="both"`).
The speaker considers K candidates, but as a Metropolis-Hastings chain:

* x₁ ~ q(· | T)  (first retrieval from the targets; so K = 1 is identical to B)
* each later step: with prob. **ρ** a *local* move, propose a SWOW associate of
  the current word, c′ ~ A(x, ·)/d(x) with A = W + Wᵀ; with prob. 1 − ρ a
  *restart*, propose a fresh retrieval c′ ~ q(· | T)
* accept with the MH probability for π(c) ∝ q(c | T) e^{βU(c)}:
  local min(1, π(c′)d(x) / π(x)d(c′)), restart min(1, e^{β(U(c′) − U(x))})
* say x_K.

Both kernels satisfy detailed balance for π, so **C at K = ∞ equals B at
K = ∞**: the two models differ only in finite-K search dynamics
(independent draws vs. a sequential, partly local chain). ρ is "how local is
the search" (0 = restarts only, 1 = pure random walk on the association network).

**Likelihood is exact, not simulated.** The chain lives on the ~11.5k-word
lexicon, so the whole distribution is pushed forward (p_{k+1} = p_k T: one
sparse mat-vec for local moves, a sorted-cumsum trick for restarts), giving
P_K(clue) for every K in one pass, ~1.5 ms per step. Checked: total variation
to B∞ → 0 as K grows, and it matches 20k simulated chains.

## Design of the quick comparison

Fit B∞ on train (fixes q, λ, κ). Then for each K, B_K re-fits only β, and C_K
re-fits β and ρ, both on a grid on train; scored on test. Cultural Codes:
2–3-target rows only, 600 sampled → 300/300 split (252 test clues in vocab).
Connector: 3-fold CV over the 60 pairs.

## Results (held-out LL per clue; `heldout_summary.csv`, `heldout_vs_K.png`)

| | K=4 | K=8 | K=16 | K=32 | K=64 | K=∞ |
|---|---|---|---|---|---|---|
| Connector B | −5.087 | −4.948 | −4.949 | −4.961 | −4.959 | −4.955 |
| Connector C (ρ fit) | −5.082 | −4.944 | −4.915 | −4.908 | **−4.896** | = B |
| Connector C ρ=1 | −5.631 | −5.461 | −5.241 | −5.031 | −4.918 | = B |
| CC B | −4.602 | −4.522 | −4.491 | −4.493 | −4.485 | −4.476 |
| CC C (ρ fit) | −4.605 | −4.510 | −4.481 | −4.467 | **−4.459** | = B |
| CC C ρ=1 | −5.094 | −4.954 | −4.785 | −4.640 | −4.513 | = B |

Paired bootstrap (`paired_bootstrap.csv`, 95% CI over boards / clues):

* **Pure local walk is strongly rejected at small K**: C(ρ=1) − B is −0.29 to
  −0.55 nats/clue for K ≤ 16 on both datasets. Human clues do not look like
  "retrieve one associate, then wander the network from there".
* **At K ≤ 8 the best chain has ρ = 0** and ties B (differences < 0.016).
* **At K = 16–64 the chosen ρ rises (0.5 → 0.8 → 0.95) and C beats both B and
  K = ∞ on Connector**: C64 − B∞ = +0.058 [0.021, 0.098], C32 − B∞ = +0.047
  [0.011, 0.084]. On Cultural Codes the same direction but within noise:
  C64 − B∞ = +0.017 [−0.016, 0.051] (C32 − B32 = +0.027 [0.003, 0.049]).
* Chosen (K, ρ) imply only ~3–8 restarts, each followed by local moves:
  "a few retrievals, each elaborated locally", reminiscent of cluster-switching
  in semantic fluency (random walks on a semantic network, Abbott, Austerweil &
  Griffiths 2015; foraging, Hills, Jones & Todd 2012).

## Signatures

* **SWOW hop distance** (`hop_distance_vs_K.png`, mean hops to targets):
  humans 1.40 (Connector) / 1.37 (CC). B and C at K ≥ 16 give 1.40–1.46,
  indistinguishable. The pure local walk is *further* from the targets at small
  K (1.76 at K = 4 vs 1.53 for B), the opposite of the "closer at small K"
  guess: the chain starts from one retrieval and wanders away.
* **RT proxy** (Connector, 60 pairs, expected candidates until a clue within δ
  nats of the best): Spearman with median human RT is +0.44 / +0.26 / −0.41 for
  B and +0.46 / +0.21 / −0.44 for C at δ = 1 / 2 / 3. The sign flips with δ and B
  vs C never differ, so this proxy does not separate the models. The best
  single predictor is simply the best achievable utility (ρ = −0.63).

## Caveats

* Quick settings: one CC split, 3 Connector folds, grid over β (14 values) and
  ρ (5 values); B∞ fitted with 80 Nelder-Mead iterations. q, λ, κ are fixed
  from B∞ for both B_K and C_K (a controlled comparison, but not the same B_K
  fits as in `run_cv.py`).
* The C advantage at large K may be a **better memory prior, not search
  dynamics**: a partly mixed local chain behaves like spreading activation over
  2–3 association steps. The control is B with a q that mixes 1- and 2-step
  SWOW associations; if that matches C, the gain is about memory, not search.
* C has one extra parameter (ρ); it is chosen on train only, and all numbers
  are held out, but the K = 32/64 edge is the selected edge of the K grid.
* `hastings=False` (a "naive" acceptance rule) is implemented but not run.

## Control: is it search or memory? (`run_spread.py`, `run_spread_mcmc.py`)

**B-spread** = Model B whose memory also reaches what C's local moves reach:
q_mem(c|t) = w₀ SWOW(t→c) + w₁ G(t→c) + w₂ G²(t→c) (G = the symmetrised graph C
walks on, G² = associates of associates), w fitted. Same splits and items.
`check_binf.py` refits plain B∞ for longer: no change (−4.4755), so the gain
below is not an optimizer artefact.

Held-out LL per clue (95% paired bootstrap CI), `spread_summary.csv`:

| | Cultural Codes | Connector |
|---|---|---|
| plain B∞ | −4.476 | −4.955 |
| best MCMC (C64, plain memory) | −4.459 | −4.896 |
| **B-spread∞** | **−4.226** | **−4.738** |
| B-spread∞ − B∞ | +0.250 [0.154, 0.351] | +0.216 [0.157, 0.275] |
| C64 − B-spread∞ | −0.233 [−0.327, −0.143] | −0.158 [−0.218, −0.099] |
| fitted weights fwd / 1-step sym / 2-step | .77 / .13 / .10 | ≈ .63 / .09 / .29 |

ε (the word-vector "noise" share of memory) drops from ~.25–.45 to ~.02–.05:
the 2-step associates replace the vector-space fallback. With B-spread, K
barely matters (Connector K=4 ≈ K=∞).

**MCMC on top of the richer memory** (`spread_mcmc_summary.csv`): C-spread vs
B-spread at the same K, Cultural Codes: +0.003 to +0.016, all CIs include 0;
Connector: ≈0 at K ≤ 32, +0.036 [0.015, 0.060] at K = 64 (+0.020 [0.004, 0.035]
vs K = ∞), a single setting out of a grid, so weak. Pure local walks are still
strongly worse at small K.

**Conclusion.** The MCMC edge was a memory effect: people's clues include
associates-of-associates more than the forward SWOW norms alone predict. Once
memory includes them, chain-based local search adds little or nothing over
independent sampling. The positive finding for the project is the memory
result (+0.22–0.25 nats/clue, the biggest gain since A → B), not MCMC.
Caveat: Connector B-spread (−4.74) is above the earlier "crowd LOO ceiling"
(−4.86). That ceiling is likely pulled down by the 30% singleton clues (a
leave-one-out crowd gives them little probability), so it is not a hard
ceiling. (The final Connector run gives the crowd reference -4.72 on 51 pairs; see
`connector_final/README.md`.)
