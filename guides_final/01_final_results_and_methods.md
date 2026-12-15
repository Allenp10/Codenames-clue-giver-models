---
title: "Final models, results and methods"
subtitle: "Codenames clue-giver project · 14 Dec 2026 · supersedes the tables and methods in wc_checks_and_methods_2026-12-14"
---

# Bottom line

1. **The pipeline is now consistent, and the story got cleaner and stronger.** Every model uses SWOW only (no word vectors anywhere), sees the complete board, is scored on the same 568 clues, and is fitted with a restart and a convergence record. The ranking is unchanged.
2. **One simple, principled improvement holds up: a richer associative memory (model B+).** Letting memory use backward associations (words that bring the target to mind) and two-step associations (associates of associates), in addition to forward associations, gains **+0.22 nats per clue** over B-∞ in 5-fold CV [+0.17, +0.27] and +0.20 [+0.07, +0.33] on the official split. It adds two fitted weights and makes the similarity "fallback" unnecessary (its weight drops to 0.5%).
3. **Once memory is right, the board adds nothing detectable.** B+ with the full listener and B+ with no board at all tie: +0.007 [−0.036, +0.048] in 5-fold. With the older forward-only memory the board term looked worth 0.04 to 0.11. So the earlier "board effect" was partly compensating for an incomplete memory.
4. **Search style still cannot be told apart.** B-16, C-16 and C-64 are all within 0.011 of B-∞. A pure random walk is worse (−0.11 at K = 64, −0.38 at K = 16).
5. **Baselines.** Exact speaker A (no memory): −0.73 [−0.85, −0.61] vs B-∞, and −0.95 vs B+. K&H: −1.17 with the same embedding as our models, −1.32 with its published embedding.
6. **Recommended thesis sentence.** "A clue is a word the targets bring to mind, directly or through one intermediate association, in either direction, weighted by its similarity to the targets. Reasoning about the rest of the board and the order of search leave no reliable trace in which clue is chosen."

![Figure 1. Held-out log-likelihood, grouped 5-fold cross-validation, 568 clues. Right: paired difference from B-∞, 95% CI from a bootstrap over boards.](figures/fig_cv5.png)

# What was fixed (and why the numbers moved)

| Issue found in the audit | Fix | Effect |
|---|---|---|
| "march" treated as missing from SWOW; it is the cue `March` | SWOW is case-folded onto the lower-case word list when loaded | +121 turns. March's row covers both senses (month, walk, parade, army). |
| B's memory used spaCy word vectors; A and K&H did not | The fallback inside memory now uses the same SWOW similarity as the listener. No word vectors anywhere. | B-∞ loses about 0.06; the comparison with A is now clean. |
| The modelled board left out the giver's other green words | They are recovered from the target-selection file and added as non-targets (found in the 14 Dec utility tests, `fixes_2026-12-14/`) | Boards now have 15 to 25 words (mean 22). Worth +0.03 on its own. The SWOW-cue rule applies to these words too, which removes 114 turns. |
| K&H used a different SWOW embedding from our models | K&H is fitted twice: published embedding and shared embedding | Shared is 0.15 better [0.08, 0.22]; both reported. |
| Simulation checks measured similarity in word-vector space | Now in SWOW space, the space the models use | A's similarity to targets is close to human; its real failure is the kind of word (see section 4). |
| No convergence record; junk in unused parameter columns | Every fit restarted once from its optimum; `params.csv` keeps both likelihoods, the convergence flag and only parameters the model uses | Largest change on restart: 0.04 nats in total training likelihood, except B-16 (0.6, Monte-Carlo noise) and the and/or-mix variant (0.6). |
| CIs resampled clues | CIs resample boards (leakage groups) | Intervals nearly unchanged. |

**Data after the fixes.** 1,441 turns with 2 or 3 targets; 101 dropped for a target that is not a SWOW cue, 553 for an assassin or bystander that is not, 114 for another green word that is not. **673 turns remain (576 with two targets, 97 with three), 568 with a scorable clue.** Official split: 548 train, 125 test turns, 100 scorable test clues. The three words that really are not SWOW cues are *roulette*, *centaur* and *undertaker*.

# 1. Results

| Model | 5-fold LL/clue | Δ vs B-∞ [95% CI] | top-5 | Official split LL/clue | Δ vs B-∞ [95% CI] |
|---|---|---|---|---|---|
| **B+** (forward + backward + two-step memory) | -4.280 | +0.219 [+0.167, +0.274] | 0.46 | -4.615 | +0.197 [+0.065, +0.327] |
| B+ with fitted and/or mix | -4.285 | +0.214 [+0.155, +0.271] | 0.46 | -4.610 | +0.202 [+0.077, +0.321] |
| B+ without the board | -4.287 | +0.212 [+0.141, +0.286] | 0.45 | -4.670 | +0.142 [+0.019, +0.267] |
| **B-∞** (forward memory) | -4.500 | — | 0.42 | -4.812 | — |
| C-16 (MCMC search) | -4.509 | -0.009 [-0.029, +0.010] | 0.42 | -4.820 | -0.008 [-0.021, +0.005] |
| C-64 (MCMC search) | -4.511 | -0.011 [-0.030, +0.008] | 0.43 | -4.816 | -0.004 [-0.015, +0.006] |
| B-16 | -4.511 | -0.011 [-0.023, +0.001] | 0.41 | -4.821 | -0.008 [-0.028, +0.010] |
| B without the board | -4.537 | -0.038 [-0.085, +0.010] | 0.42 | -4.922 | -0.110 [-0.196, -0.028] |
| walk-64 | -4.608 | -0.108 [-0.151, -0.065] | 0.41 | -4.939 | -0.126 [-0.219, -0.042] |
| B-1 (first thing to mind) | -4.815 | -0.315 [-0.384, -0.249] | 0.37 | -5.159 | -0.346 [-0.462, -0.217] |
| walk-16 | -4.883 | -0.384 [-0.449, -0.318] | 0.40 | -5.239 | -0.427 [-0.552, -0.291] |
| **A** (exact, no memory) | -5.225 | -0.726 [-0.847, -0.607] | 0.30 | -5.304 | -0.491 [-0.805, -0.207] |
| K&H, shared embedding | -5.664 | -1.165 [-1.295, -1.029] | 0.31 | -6.025 | -1.212 [-1.529, -0.881] |
| K&H, as published | -5.815 | -1.315 [-1.469, -1.155] | 0.29 | -6.261 | -1.448 [-1.808, -1.079] |
| uniform | -9.327 | -4.827 [-5.058, -4.600] | 0.00 | -9.327 | -4.515 [-5.096, -3.936] |

5-fold: 568 clues, folds grouped by board. Official split: 100 test clues. Use the 5-fold columns as the main result; the official split has intervals two to three times wider and gives the same ordering (Figure 2).

**Contrasts worth quoting (5-fold; official split in brackets).**

* B+ minus B+ without the board: **+0.007 [−0.036, +0.048]** (official: +0.055 [−0.005, +0.122]).
* B-∞ minus B without the board: +0.038 [−0.010, +0.085] (official: +0.110 [+0.028, +0.196]).
* B+ minus A: +0.945 [+0.812, +1.075] (official: +0.689 [+0.377, +1.030]).
* B+ minus K&H, shared embedding: +1.384 [+1.246, +1.518].
* Fitted and/or mix on top of B+: −0.005 [−0.025, +0.011]. Not worth a parameter.

![Figure 2. The same models on the team's official split, 100 held-out clues.](figures/fig_team.png)

# 2. The improvement test

Run before the final run, on the corrected data without the extra green words (787 turns, 672 clues), same grouped folds, each variant fully refitted with a restart. Baseline is the all-SWOW B-∞ (−4.565 on those rows). Script: `explore_memory.py`; results in `results/explore_memory/`.

| Change to B-∞ | Extra parameters | Δ held-out LL/clue [95% CI] | Verdict |
|---|---|---|---|
| Backward + two-step memory + fitted and/or mix | 3 | +0.235 [+0.186, +0.283] | keep (without the mix) |
| Two-step associations only | 1 | +0.171 [+0.134, +0.210] | most of the gain |
| Backward associations only | 1 | +0.084 [+0.038, +0.130] | helps |
| Fitted mix between "and" and "or" when combining targets | 1 | +0.032 [+0.013, +0.052] | small; vanishes once memory is richer |
| Pure "or" (think of one target at a time) | 0 | about −0.18 (4 of 5 folds run) | clearly worse |
| Utility divided by the number of targets | 0 | about −0.02 (3 of 5 folds run) | no |
| Complete board (`fixes_2026-12-14/`) | 0 | +0.028 [+0.017, +0.039] | keep, it is a data correction |
| Other guesser, utility and assassin forms (`fixes_2026-12-14/`) | — | −0.54 to +0.01 | none survive |

The fitted memory weights are stable across folds: **forward 0.68 to 0.73, backward 0.12 to 0.16, two-step 0.14 to 0.18.**

**Why this is principled, not a hack.** It is supported without any model: 79% of human clues are a forward SWOW associate of at least one target, 90% are a forward or backward associate, and the remaining 10% are all reachable in two steps. The forward-only memory gave that last group almost no probability, which is what the similarity fallback was papering over. Two related points: how the two targets are combined barely matters once memory is right (the strict "and" stays), and the similarity space is now SWOW everywhere.

# 3. Methods (what the code does now)

## 3.1 Data

* **Clues.** Cultural Codes clue-generation task (Shaikh et al., 2023): 7,703 turns, each with a board, the giver's chosen targets and one typed clue. We keep turns with 2 or 3 targets (1,441).
* **Board.** The complete board the giver saw: targets, the giver's other green words that are still in play (recovered from the dataset's target-selection file), 3 assassins and the bystanders. 15 to 25 words, mean 22.
* **SWOW rule.** A turn is kept only if every board word is a SWOW-EN18 cue (matching ignores capitalisation). Three board words are not cues: *roulette*, *centaur*, *undertaker*. 673 turns remain.
* **Vocabulary.** 11,487 lower-case single words (11,481 SWOW cues plus 6 board-only words). After removing stopwords and board-only words, 11,298 are candidate clues. A clue is legal for a board if it is not a board word and shares no stem of four or more letters with one: 11,193 to 11,267 legal clues per board, written $V$.
* **Scorable clues.** A human clue is scored if it is in $V$: 568 of 673. The rest are mostly proper nouns and creative spellings (*vegas*, *batman*, *007*) and are excluded for every model.
* **Split.** The team's official grouped split (seed 42; no board, assassin set or player-profile pair in both train and test), and 5-fold CV over the same groups. "Held-out" means new boards, not new words: all turns are built from 97 board words.
* **Memory norms.** SWOW-EN18 R123 strengths, restricted to the vocabulary and renormalised. $W(t\to c)$ is the share of responses to cue $t$ that were $c$.
* **Similarity.** One space for everything: PPMI of the symmetrised SWOW graph, 300-d SVD, cosine $s(c,w)$.
* **Frequency.** SUBTLEX-US log frequency, z-scored: $f(c)$.

## 3.2 Shared pieces

**Literal listener.** $L_0(w\mid c)=\exp(\lambda s(c,w))\,/\sum_{w'\in\mathcal B}\exp(\lambda s(c,w'))$ over the board $\mathcal B$. $\lambda=5.6$ is fixed, taken from a fit of model A to the separate Connector dataset in the same space.

**Utility.** $P_{\text{win}}(c)$ is the probability that the listener's first $n$ picks, without replacement, are exactly the $n$ targets. $U(c)=\log P_{\text{win}}(c)-\kappa\sum_{a\in\text{assassins}}L_0(a\mid c)$.

**Memory for one target.**
$$q_t(c)=(1-\varepsilon)\,m_t(c)+\varepsilon\,\frac{\exp(\alpha\, s(c,t)+\omega f(c))}{\sum_{c'\in V}\exp(\alpha\, s(c',t)+\omega f(c'))}$$

* B family: $m_t(c)=W(t\to c)$, forward associations, renormalised over $V$.
* **B+**: $m_t(c)=w_f\,W(t\to c)+w_b\,\dfrac{W(c\to t)}{\sum_{c'}W(c'\to t)}+w_2\,G^2(t\to c)$, with $w_f+w_b+w_2=1$ fitted. $G$ is one step on the symmetrised SWOW graph ($G(x\to y)\propto W(x\to y)+W(y\to x)$), so $G^2$ is "an associate of an associate". Each part is renormalised over $V$.

**Compound cue.** $q(c\mid T)\propto\big(\prod_{t\in T}q_t(c)\big)^{1/n}$: a word comes to mind to the extent that all targets point to it.

## 3.3 The models

| Model | $P(c\mid\text{board})$ | Fitted parameters |
|---|---|---|
| Uniform | $1/\lvert V\rvert$ | none |
| A, exact speaker | $\propto\exp(\beta U(c)+\omega f(c))$ | $\beta,\omega,\kappa$ |
| B-1 | $q(c\mid T)$ | $\alpha,\omega,\varepsilon$ |
| B-K | draw $c_1..c_K\sim q$ with replacement, say $c_k$ with probability $\propto e^{\beta U(c_k)}$ | $\beta,\alpha,\omega,\varepsilon,\kappa$ |
| B-∞ | $\propto q(c\mid T)\,e^{\beta U(c)}$ | $\beta,\alpha,\omega,\varepsilon,\kappa$ |
| **B+** | B-∞ with the richer memory $m_t$ | the five above $+\ w_b, w_2$ |
| No-board controls | $\propto q(c\mid T)\exp\big(\beta\sum_t s(c,t)\big)$, with B's or B+'s memory | as the parent, without $\kappa$ |
| C-K, MCMC speaker | last state of a $K$-step Metropolis-Hastings chain with target B-∞; with probability $\rho$ a hop to a SWOW neighbour, otherwise a fresh draw from $q$ | $\rho$ and a $\beta$ factor, grid on 150 training turns; the rest from B-∞ |
| walk-K | C-K with $\rho=1$ | $\beta$ factor |
| K&H (Kumar & Hawkins, 2025) | $\propto\exp\big(a[(1-w)L_0^{KH}(T\mid c)+w\,\text{cdf}(c,b)]\big)$; cdf from 1,000 restart walks per target; $L_0^{KH}$ over all $n$-word subsets of the board | $a,w,b$ on their grid |

Notes to carry into the paper:

* A is B-∞ with $\varepsilon=1$ and $\alpha=0$ (memory reduced to a frequency prior).
* The same symbol is not the same quantity in every model. $\beta$ multiplies $\log P_{\text{win}}$ in A and B but a sum of cosines in the no-board controls. $\omega$ acts directly in A but only inside the $\varepsilon$ part in B.
* In B-1 the fitted $\varepsilon$ is 0.84 to 0.90: with SWOW-only memory, "say the first thing that comes to mind" is mostly SWOW similarity, not raw association. Don't call it pure free association.
* K&H "shared embedding" uses the same $s(c,w)$ as our models inside its listener; "as published" uses K&H's own SWOW embedding file, which has no entry for *march*. Its walks run on the full 12,217-cue SWOW graph in both cases. The fitted grid point is interior ($a=14$, $w\approx0.6$, $b=512$).

## 3.4 Fitting and evaluation

* **Fitting.** Maximum likelihood on training turns only, Nelder-Mead, then one restart from the optimum. K&H by exhaustive grid.
* **Score.** Held-out log-likelihood of the human clue in nats per clue, every model normalised over the same $V$. Top-5 is the share of test clues in the model's five most likely.
* **Comparison.** Paired differences on the same clues, 95% CI from 5,000 bootstrap resamples of boards (leakage groups).

## 3.5 Fitted parameters (range over the 5 folds)

| Model | $\beta$ | $\alpha$ | $\omega$ | $\varepsilon$ | $\kappa$ | memory weights (fwd / back / two-step) |
|---|---|---|---|---|---|---|
| B+ | 1.11 to 1.18 | not identified | 0.5 to 2.0 | 0.001 to 0.014 | 0.01 to 0.75 | 0.68–0.73 / 0.12–0.16 / 0.14–0.18 |
| B-∞ | 1.20 to 1.29 | 9.0 to 10.2 | 0.60 to 0.70 | 0.22 to 0.25 | 0.00 | forward only |
| B without the board | 4.27 to 4.38 | 9.3 to 10.3 | 0.54 to 0.65 | 0.19 to 0.22 | — | forward only |
| A | 2.71 to 2.79 | — | 1.03 to 1.09 | — | 0.00 | — |

Two things to say plainly. In B+ the fallback weight $\varepsilon$ is below 1.5%, so $\alpha$ and $\omega$ inside it are not identified (one fold puts $\alpha$ at 0.02); report B+ as "memory weights plus $\beta$". And the assassin weight $\kappa$ fits to zero in B-∞ and A on complete boards and is unstable in B+: **there is no evidence in these data that givers avoid the assassin**, and $\kappa$ should not be interpreted.

# 4. Simulation checks, redone in SWOW space

Each model at its parameters from the official training rows, exact expected statistics over the 568 scorable turns (`wc_checks/ppc.py`, results in `results/wc_checks_final/`).

![Figure 3. Simulated versus human clues. Dot = model mean; red line and band = human mean and its 95% bootstrap interval. K&H here is the shared-embedding fit.](figures/ppc_stats.png)

* **B+ is the closest to people overall.** It matches similarity to the targets (0.269 vs 0.275), word frequency (0.91 vs 0.93) and the share of clues that are forward associates (77% vs 79%).
* **B+ reduces the main misfit of the old memory.** Clues that are associates of every target: humans 28%, B-∞ 35%, B+ 33%. Better, still too high.
* **A does not fail on similarity.** In the space it uses, its clues are almost as similar to the targets as human clues (0.260 vs 0.275). It fails on the kind of word: 51% of its clues are associates of a target against 79% for humans, and 12% are associates of every target against 28%. So A should not be described as picking words "similar in vector space".
* **All listener-based models are a little too careful.** The safety margin (weakest target minus closest other board word) is −0.049 for humans and −0.030 for B+ and B-∞; the no-board control (−0.064) is on the other side. Humans sit between using the board fully and not at all.
* **K&H gives frequent, weakly related words** (similarity 0.17, frequency 1.16).

# 5. Model and parameter recovery for the final models

Simulated data on the real boards, 568 clues per data set, from each model at its official-training fit; every model then fitted to every data set (`wc_checks/recovery_final.py`, results in `results/wc_checks_final/`). Two data sets per generating model. B-16 and the MCMC models are left out (too slow to fit 14 times each).

**Model recovery: perfect.** The generating model wins by AIC and by BIC in 14 of 14 data sets, including B+ against its own no-board control. Cell = how far each fitted model is behind the winner, in AIC units per clue (rows = generating model):

| Generated by | B+ | B+ no-board | B-∞ | B no-board | B-1 | A | K&H |
|---|---|---|---|---|---|---|---|
| B+ | **0** | 0.043 | 0.226 | 0.292 | 0.503 | 0.866 | 1.275 |
| B+ no-board | 0.051 | **0** | 0.256 | 0.217 | 0.432 | 1.038 | 1.289 |
| B-∞ | 0.007 | 0.080 | **0** | 0.079 | 0.283 | 0.621 | 1.172 |
| B no-board | 0.060 | 0.006 | 0.077 | **0** | 0.201 | 0.881 | 1.196 |
| B-1 | 0.045 | 0.137 | 0.004 | 0.002 | **0** | 1.190 | 1.319 |
| A | 0.007 | 0.324 | 0.003 | 0.319 | 0.358 | **0** | 1.745 |
| K&H | 0.707 | 0.706 | 0.847 | 0.850 | 0.906 | 1.637 | **0** |

* **B+'s win is not built in.** On data generated by B-∞ (forward memory only), B-∞ wins and B+ only ties it within its parameter penalty. So the +0.22 on human data is evidence for the richer memory, not a by-product of extra flexibility.
* **The board question has only modest power.** If givers used the board as B+ says, the no-board control would be about 0.04 nats per clue worse. The human-data difference is +0.007 [−0.036, +0.048], which does not exclude 0.04. So the correct statement stays "no reliable evidence that the board matters", not "the board does not matter".
* **Nested models behave.** Simpler generating models (A, B-1) are fitted almost as well by the larger models that contain them (0.003 to 0.007), and lose only through the parameter penalty.

**Parameter recovery for B+** (8 data sets at random parameters around the fit): $\beta$ r = 0.95, backward weight r = 0.97, two-step weight r = 0.96. **$\kappa$ r = 0.72**, with errors up to 3 on a 0 to 3 range. The memory weights can be interpreted; the assassin weight cannot.

*Paste-ready paragraph.* "To check that the comparison can discriminate between the models, we simulated 568 clues on the real boards from each model at its fitted parameters and fitted every model to each synthetic data set. The generating model was recovered in all 14 cases, including the richer-memory speaker against its no-board control and against the forward-only speaker. The choice sensitivity and the memory weights of the richer-memory speaker were recovered well (r ≥ .95); the assassin penalty was not (r = .72), so we do not interpret it."

# 6. Still open (say these in the paper)

* **The board null is a null.** The CI for B+ against its no-board control is ±0.04 nats in 5-fold, and the official split leans positive (+0.055 [−0.005, +0.122]). Write "no reliable evidence", not "people ignore the board".
* **B+ was chosen on the same folds it is scored on** (five variants were compared). The gain is about five times its CI half-width and holds on the official split, so selection cannot explain it, but say that the variant was selected by cross-validation.
* **No giver identities**, one clue per turn, 97 distinct board words. Conclusions are about boards, not people or new words.
* **15% of human clues are unscorable** (outside the vocabulary), for every model.

# 7. Reproduce

From `outputs/codenames_models/` (4 cores; an interrupted run resumes when relaunched):

    python run_spec.py --split cv5  --final --rich back+two,back+two+pm,nb-back+two    # about 85 min
    python run_spec.py --split team --final --rich back+two,back+two+pm,nb-back+two    # about 30 min
    python plot_final.py results/spec_cv5_final
    WC_MEMORY=final WC_RICH=back+two python wc_checks/ppc.py                           # about 8 min
    WC_MEMORY=final python wc_checks/plot_ppc.py
    WC_MEMORY=final python wc_checks/recovery_final.py                                 # about 100 min
    python explore_memory.py                                                           # improvement test

Results: `results/spec_cv5_final/`, `results/spec_team_final/` (summary, per-clue log-likelihoods, parameters with convergence flags, figures), `results/wc_checks_final/`, `results/explore_memory/`. Earlier folders are untouched and superseded.
