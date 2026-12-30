# Red vs. Blue: self-play for robust intrusion detection

Red perturbs attack flows to get past a network intrusion detector. Blue adapts the detector to
catch them. They play over many rounds while a referee checks and scores every attack. The research
question is whether self-play makes a detector harder to evade, including by attacks and attack
families it never trained on, without hurting its accuracy on normal traffic.

**Status:** the CPU experiment on CIC-IDS2017 is finished, with 3 seeds. **Self-play made the detector
harder to evade than no defense, but standard PGD adversarial training (B2) did better on every attack
tested. No model detected the held-out attack family.** See [Results](#results). The LLM agents and
the ViT haven't been tested on this dataset. Synthetic runs only show that the code works. Their
figures, tables and dashboard pages say so.

**Safety:** Red only changes preprocessed numeric features. The project can't create or send network
packets, and contains no exploit code.

## How it works

```
CIC-IDS2017 zip -> clean -> split -> select 64 features -> 8x8 images + mutability mask
                                                              |
      +-------------------------------------------------------+
      v
red_plan -> red_attack -> referee_score -> blue_plan -> blue_defend -> referee_test -> stop_check
   ^                                                                                      |
   +-------------------------------------- next round ------------------------------------+
```

| Part | What it does | Code |
|---|---|---|
| Red | Chooses targets, methods and ε (random, UCB or LLM), then attacks with FGSM, PGD, AdvGAN, Boundary, or PGD transferred from a copy of the detector | `src/agents/red_strategist.py`, `src/attacks/` |
| Referee | Rejects attacks that break the mask, ε, value range, or flow rules. Also reports plausibility, without rejecting attacks for it | `src/arena/referee.py` |
| Blue | Can retrain, change the threshold, turn on a purifier, explain decisions with Grad-CAM, and write alerts. Any change that costs too much clean accuracy is undone | `src/agents/tools.py` |
| Arena | Runs the LangGraph loop, replay buffer, league of past generators, ε curriculum, and checkpoints | `src/arena/` |
| Evaluation | Compares baselines, self-play and ablations over several seeds | `src/eval/` |

## Setup

Requires Python 3.11 or later.

```
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS or Linux
pip install -r requirements-dev.txt
pytest -q
```

### Try it without the dataset

```
python -m src.data.synthetic
python -m src.data.pipeline --config configs/smoke.yaml
python run_selfplay.py --config configs/smoke.yaml --name smoke_game
streamlit run dashboard/app.py
```

### Run the real experiment

1. Open the [CIC-IDS2017 page](https://cicresearch.ca/CICDataset/CIC-IDS-2017/). It may ask for your
   details. Download `MachineLearningCSV.zip` and save it in `data/raw/`. There's no need to extract
   it, because the pipeline reads straight from the zip.
2. Run these commands. On a machine with a GPU, use `configs/default.yaml` instead of
   `configs/cpu.yaml`.

```
python -m src.data.pipeline --config configs/cpu.yaml
python -m src.eval.benchmark --config configs/cpu.yaml --suite cic_cpu --seeds 0 1 2
python -m src.eval.plots --config configs/cpu.yaml --suite cic_cpu
```

If the benchmark is interrupted, run the same command again: it skips finished results and resumes
unfinished games from their last complete round. Interrupted training and evaluation start over.
A run can't be resumed with different settings or data. On a machine with 8 GB of RAM, close other
apps first. In testing, the PC ran out of memory even though the benchmark itself used only about
1.2 GB. Add `--vit` to also train the ViT, which is slow on a CPU.

Results go to `experiments/<suite>/`: `summary.md`, `summary.json` and `figures/`.

### Use an LLM

Any OpenAI-compatible API works, including Ollama. Settings are read only from environment variables,
so keys never end up in configs, checkpoints or logs. Agents send the LLM round statistics, never raw
traffic.

| Variable | Example |
|---|---|
| `RVB_LLM_BASE_URL` | `http://localhost:11434/v1` |
| `RVB_LLM_MODEL` | the model's name |
| `RVB_LLM_API_KEY` | not needed for local models |

```
python run_selfplay.py --config configs/cpu.yaml --name llm_game --red llm --blue llm
```

If you choose an LLM without configuring it, the run stops with an error. If the LLM fails during a
game or gives an invalid plan, UCB (for Red) or fixed rules (for Blue) take over for that decision.
Each fallback is logged and counted in the results, so it never passes as an LLM decision. The
benchmark skips `ours_llm` if no LLM is configured.

## What gets compared

| Name | Description |
|---|---|
| `b1` | CNN with no defense |
| `b2` | CNN with PGD adversarial training, at the benchmark's ε |
| `b3_random`, `b3_ucb` | Self-play with a random or UCB Red planner and a rule-based Blue |
| `ours_llm` | Self-play with an LLM planning for both sides |
| `no_replay`, `no_mask`, `no_plausibility`, `no_purifier` | `b3_ucb` with one part removed |

`ours_llm` changes both planners, so comparing it with `b3_ucb` can't show which planner caused a
difference. To test Red's LLM planner alone, use `--red llm --blue rules` in `run_selfplay.py`. B2
trains at the same ε the benchmark uses, which makes it a strong baseline. It may beat self-play, and
if so the results will show it.

## Results

These results use `configs/cpu.yaml` on CIC-IDS2017 with seeds 0, 1 and 2. Values are percentages:
mean ± sample standard deviation across seeds. Apart from clean F1 and false positives (FPR), they
show the share of attack flows detected. PGD and the repaired worst case use L∞ attacks at ε = 0.10.
C&W uses the L2 budget described below. The repaired worst case counts flows caught under all three
of FGSM, PGD and AdvGAN, after repairing each attack to follow the flow rules.

| Variant | Clean F1 | FPR | PGD | Worst case (repaired) | C&W (unseen) | Held-out botnet |
|---|---|---|---|---|---|---|
| `b1` | 99.0 ± 0.3 | 0.5 ± 0.3 | 0.0 ± 0.0 | 4.1 ± 3.2 | 2.0 ± 2.4 | 0.0 ± 0.0 |
| `b2` | 98.3 ± 0.5 | 2.6 ± 1.1 | 96.2 ± 2.8 | 96.9 ± 2.6 | 77.3 ± 13.5 | 0.0 ± 0.0 |
| `b3_random` | 98.2 ± 0.7 | 1.8 ± 0.8 | 30.2 ± 3.6 | 43.8 ± 4.6 | 10.2 ± 3.9 | 0.0 ± 0.0 |
| `b3_ucb` | 98.0 ± 0.6 | 2.1 ± 0.3 | 37.6 ± 30.2 | 50.3 ± 33.7 | 17.3 ± 8.3 | 0.0 ± 0.0 |
| `no_replay` | 98.8 ± 0.3 | 1.1 ± 0.7 | 2.8 ± 3.5 | 11.4 ± 2.3 | 4.0 ± 1.8 | 0.0 ± 0.0 |
| `no_mask` | 97.8 ± 0.9 | 2.7 ± 1.3 | 21.4 ± 19.7 | 31.3 ± 25.4 | 9.8 ± 7.7 | 0.0 ± 0.0 |
| `no_plausibility` | 98.0 ± 0.3 | 2.0 ± 0.8 | 40.0 ± 31.4 | 49.8 ± 31.7 | 12.4 ± 5.7 | 0.0 ± 0.0 |
| `no_purifier` | 98.1 ± 0.5 | 2.5 ± 0.6 | 24.4 ± 20.9 | 45.2 ± 36.1 | 4.4 ± 3.1 | 0.0 ± 0.0 |

Each seed used 400 flows each for FGSM, PGD and AdvGAN, 150 for C&W, 24 for Boundary and 200 botnet
flows. No result had an attack warning, but those checks can't catch every problem.

- **B2 beat self-play**, including at ε = 0.15, where it caught 81% of PGD attacks and both self-play
  versions caught under 3%. At ε = 0.30, all four main models caught none. B2 trains at ε = 0.10, the
  same size used in the main benchmark.
- **There's no clear winner between UCB and random.** On seeds 0, 1 and 2, UCB caught 62%, 47% and 4%
  of PGD attacks. Random caught 29%, 27% and 34%.
- **Blue's adaptation was inconsistent.** The guardrail undid many retrains. In the UCB games, Blue
  kept 4, 6 and 1 retrains on seeds 0, 1 and 2. This may help explain the differences between seeds,
  but the experiment doesn't prove it.
- **Without replay, all 28 retrains across the 3 seeds were undone.** Replay seems important for
  keeping retrains within the accuracy limit. The low score mostly reflects Blue failing to adapt.
- **The other ablations are inconclusive** because the seeds vary so much. For seed 0, `no_replay` and
  `no_mask` ended with the same detector. Both undid every retrain and kept only the same purifier.
- **Nothing here shows better detection of new attack families.** Every model missed all 200
  held-out botnet flows on every seed, even without perturbation.
- **The image layout showed no benefit on clean data.** The MLP's mean macro-F1 was 99.6, compared
  with 99.0 for the CNN. The MLP wasn't tested against attacks.

**These results are not an independent test.** The plausibility rule was changed after seeing seed 0
benchmark results, and all three seeds use the same benchmark flows. Confirming the results needs
new, unused flows. Three seeds are also too few for strong conclusions, and the ± values aren't
confidence intervals. See [Limitations](#limitations).

The run was interrupted by out-of-memory errors and one segmentation fault, then resumed from saved
results and rounds. The segmentation fault's cause is unknown. It didn't happen again after a restart.

## Lower-learning-rate follow-up

The lower retraining learning rate was chosen on seed 0, where the fixed success check improved PGD
probe detection while keeping median FPR within the allowed margin. It was then checked on seeds 3-7
before one final evaluation on a fresh, unused-flow set. The final evaluation used the same attack
budgets and counts as the existing benchmark: 400 flows for FGSM, PGD and AdvGAN, 24 for Boundary,
150 for C&W, and held-out probes where rows existed.

The fresh set was made from CIC-IDS2017 rows not used in train, validation, test, old benchmark or
holdout, with duplicate rows removed. It comes from the same CIC-IDS2017 captures as the existing
data, not a new capture or data source. No unused botnet flows remained after exclusions and
deduplication, so the botnet held-out-family check could not add any fresh rows.

Fresh-set median and seed range are shown below for the choices fixed before evaluation:

| Variant | Clean F1 median (range) | FPR median (range) | PGD median (range) | Repaired worst case median (range) |
|---|---|---|---|---|
| `b2` | 97.60% (92.41-99.29%) | 4.47% (1.10-13.98%) | 98.50% (95.00-99.25%) | 98.50% (95.00-99.25%) |
| `0.0005` self-play | 98.18% (97.05-99.16%) | 2.00% (0.67-2.94%) | 62.75% (5.50-72.00%) | 62.75% (5.50-72.00%) |
| `0.00025` self-play | 98.82% (97.82-99.01%) | 2.14% (1.23-3.10%) | 71.25% (70.75-79.25%) | 71.25% (70.50-79.25%) |

- **B2 still wins on fresh flows.** Its median PGD and repaired worst-case detection were 98.50%;
  both self-play variants were below 72% on those measures. B2's median clean F1 was 97.60%,
  compared with 98.18% at 0.0005 and 98.82% at 0.00025, but B2's much stronger attack detection
  remained decisive.

## Choices that affect the results

Some of these differ from the original design, mostly because following it exactly would have made
the detector look more robust than it is.

- **Boundary and C&W have an L2 budget in the benchmark.** They minimise L2 distance, so they often
  change a few features a lot. Clipping that to the L∞ budget broke attacks that had worked. On a
  small synthetic test, C&W detection was 0% before clipping and 78% after. Their budget is instead
  ε·√(number of changeable features), the smallest L2 ball containing the whole L∞ budget. In the
  arena, Red's attacks always have to meet the L∞ limit. ART's L∞ version of C&W was tried too, but
  evaded no flows in that test, even though PGD evaded most of them.
- **C&W and Boundary search inside the mask.** ART's versions don't support masks. Restoring fixed
  features after the attack would also make it look weaker than it is.
- **Attacks target the whole defense.** That includes the purifier and decision threshold, so a
  purifier can't look strong just because attacks ignored it. A new AdvGAN generator is trained
  against each model.
- **Failed attacks are flagged.** Results include a warning if PGD is weaker than FGSM, C&W is much
  weaker than PGD, or detection improves as ε grows. These checks can't catch every problem.
- **Nothing is fitted on evaluation data.** Flows are split first. Feature selection, feature order
  and scaling use training rows only. Images that appear in an earlier split are removed from later
  ones.
- **The agents can't see evaluation results.** Each round's test-split and held-out checks are only
  logged. The benchmark split isn't used until a model is final.
- **A signed log is applied before min-max scaling.** Flow features span many orders of magnitude.
  With min-max scaling alone, most values would be squeezed close to 0.
- **The stopping rule waits for the full ε.** Evasion is naturally low while ε is small, so early
  rounds don't count towards the "under 5% for three rounds" rule.
- **The arena won't start with a broken detector.** The baseline needs a validation macro-F1 of at
  least 0.8 by default. Beating a detector that doesn't work proves nothing.
- **BatchNorm averages are frozen while Blue retrains.** Updating them on batches full of adversarial
  flows ruined clean accuracy, so the guardrail kept undoing Blue's defenses.
- **UCB scores families and methods separately.** There are too many pairs to learn each one in a
  10- to 15-round game.

## Limitations

- **Changed flows may not be possible on a real network.** The flow rules cover min ≤ mean ≤ max and
  columns that repeat the same quantity. They don't cover every link between features, such as
  duration and rates. Benchmark attacks must meet the mask and budget but not the flow rules.
  On CIC-IDS2017, almost none of them follow the rules. The benchmark therefore also repairs FGSM, PGD
  and AdvGAN attacks to follow them, and reports `robust_repaired` and "Worst case (repaired)". These
  attacks weren't planned around the rules, so a smarter attacker could do better. Boundary and C&W
  have no repaired score, because repair can break their L2 limit.
- **Plausibility is reported but doesn't reject attacks, unlike in the original design.** Red trains
  the discriminator. With it rejecting attacks, the seed 0 CIC-IDS2017 games dropped almost every
  strong attack, so Blue rarely adapted and games could end early while it was still easy to evade.
  The cause was checked on training and validation flows, but **this change was made after seeing
  seed 0 benchmark results**, including better results without the check. Later results on the same
  benchmark flows are therefore not an independent test. `no_plausibility` now only removes the
  discriminator from the generator's training.
- **Flows changed at ε = 0.10 look unlike real attacks.** A separate nearest-neighbour check accepted
  none of them, so robustness at that ε doesn't prove robustness to realistic attacks.
- **CIC-IDS2017 has known labelling and flow-generation problems**, and destination port can give the
  answer away. Good results on it don't guarantee good results on live traffic.
- **The held-out family is one family (botnet).** It can't show that the detector handles every new
  kind of attack.
- **Heartbleed (11 flows) and Infiltration (36 flows) are too rare** to draw conclusions about.
- **Small samples are noisy.** The CPU config uses few Boundary and C&W flows. Check the flow counts
  under the results table, and run at least three seeds.
- **Not included:** UNSW-NB15 cross-dataset testing and the USTC-TFC2016 packet version (both optional
  in the design), and 16×16 DeepInsight layouts. The ViT has 4 layers by default, not ViT-Tiny's 12.
  Grad-CAM is built in, and JSON files replace MLflow, which keeps the install small.

## Dataset citation

I. Sharafaldin, A. Habibi Lashkari and A. A. Ghorbani, "Toward Generating a New Intrusion Detection
Dataset and Intrusion Traffic Characterization", ICISSP 2018.
