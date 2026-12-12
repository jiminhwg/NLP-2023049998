# Transferability of LLM-generated adversarial examples across BERT-family models

The experiment compares a word-level attack (TextFooler) with iterative LLM sentence rewriting on SST-2 and measures how often an adversarial example built against one classifier also fools the other two.

Repository: https://github.com/jiminhwg/NLP-2023049998

```
git clone https://github.com/jiminhwg/NLP-2023049998.git
cd NLP-2023049998
```

## Contents

```
hw3_experiment.ipynb         HW3 run (final results): source-specific LLM seeds, package versions, second judge; needs a GPU
hw2_experiment.ipynb         HW2 run: one LLM seed per sentence shared by all three source classifiers
reproduce_tables.py          recomputes the tables from the saved results; CPU only
requirements.txt             packages for reproduce_tables.py
README.md
results_hw3/                 saved outputs of the HW3 run (final)
  main_textfooler.jsonl        one record per (source classifier, sentence) for TextFooler
  main_llm_v4.jsonl            same for LLM rewriting
  judge_cache.json             sentiment judgments (Qwen) for every text the judge saw
  judge2_cache.json            sentiment judgments (second judge) for the originals and every valid rewrite
  main_transfer_table.csv      per-pair transfer table (written by the notebook, Section 5.2)
  handcheck.csv                sampled examples with method and source (not blind)
  handcheck_blind.csv          the same sample, shuffled, without the method; contains my labels
  handcheck_key.csv            method and source for each row of handcheck_blind.csv
  random_examples.csv          seeded random sample of valid and failed attacks (written by reproduce_tables.py)
results/                 saved outputs of the HW2 run, kept for comparison (main_llm_v3.jsonl and the matching files)
```

Model checkpoints are not included; they are downloaded from Hugging Face at run time.

## Environment

**HW3 notebook (Kaggle, Tesla T4, Internet on).** Versions printed by Section 1.2 of `hw3_experiment.ipynb`:

| Package | Version |
|---|---|
| Python | 3.13.16 |
| torch | 2.11.0+cu130 |
| transformers | 4.57.6 |
| textattack | 0.3.11 |
| sentence-transformers | 5.7.0 |
| datasets | 4.8.5 |
| accelerate | 1.15.0 |
| pandas | 2.3.3 |
| numpy | 2.1.3 |
| scikit-learn | 1.6.1 |
| nltk | 3.9.1 |

Total run time of the HW3 run: `3 h 38 min`. The HW2 run took 3 h 14 min; its package versions were not recorded.

**Tables script (`reproduce_tables.py`).** Python 3 with `pandas` and `numpy`. It was tested in a clean directory with Python 3.12.3, pandas 3.0.6 and numpy 2.5.4, not in the Kaggle environment above.

Models and data come from Hugging Face and are not pinned to a revision:

| Role | Name |
|---|---|
| Classifier | `textattack/bert-base-uncased-SST-2` |
| Classifier | `textattack/roberta-base-SST-2` |
| Classifier | `distilbert/distilbert-base-uncased-finetuned-sst-2-english` |
| Rewriting model and first sentiment judge | `Qwen/Qwen2.5-3B-Instruct` (fp16) |
| Second sentiment judge | `microsoft/Phi-3.5-mini-instruct` (fp16); license: `[TODO: check the model page]` |
| Similarity encoder | `sentence-transformers/all-MiniLM-L6-v2` |
| NLI check | `roberta-large-mnli` |
| Data | GLUE SST-2 (`load_dataset('glue', 'sst2')`), validation split; license: `[TODO: quote the dataset card]` |

## Reproducing the HW3 tables

### From the saved results (no GPU)

```
pip install -r requirements.txt
python reproduce_tables.py --results_dir results_hw3/ --llm_file main_llm_v4.jsonl --out_csv per_pair_table.csv --examples_csv results_hw3/random_examples.csv
```

The script prints one block per result. Fill in the paper's table numbers in the first column.

| Paper table / content | Corresponding script output |
|---|---|
| **Table 1.** Valid source attack rates and counts | `Source success` — last column (`valid`) |
| **Table 2.** Conditional transfer rates and LLM–TextFooler differences with confidence intervals | `Per-pair transfer`; also saved to `per_pair_table.csv` (identical to `results_hw3/main_transfer_table.csv`) |
| **Table 3.** Pooled conditional and unconditional transfer rates at similarity threshold 0.80 (exploratory) | `Pooled transfer` — threshold `0.8` |
| **Appendix: TextFooler attack funnel** — success rates before and after each validity check | `Source success` — columns `fooled`, `sim_ok`, and `valid` |
| **Appendix: Classifier query usage** — mean queries per attack and per valid attack | `Classifier queries` |
| **Appendix: Similarity sensitivity analysis** — pooled transfer rates at threshold 0.85 | `Pooled transfer` — threshold `0.85` |
| **Appendix: Unique-text analysis** — transfer rates after removing examples whose exact text is valid for another source | `Exploratory: examples whose exact text is valid on another source` — line `unique-text only` |
| **Appendix: Second sentiment judge** — second-judge counts and results for examples accepted by both judges | `Second sentiment judge` (reads `judge2_cache.json`) |
| **Appendix: Manual sentiment evaluation** — hand-check counts and Wilson confidence intervals | `Hand-check counts` (reads `handcheck_blind.csv` and `handcheck_key.csv`, or `handcheck.csv`) |
| **Appendix: Qualitative examples** — randomly selected adversarial examples | `--examples_csv` |

### Only in the notebook (needs the GPU and the models)

| Content | Notebook section |
|---|---|
| Clean accuracy of the three classifiers (checkpoint table) | 2.1 (checkpoint IDs: 1.4) |
| Judge agreement with the gold labels on the original sentences, 96.0% | 3.2 |
| TextFooler and LLM attacks | 4.1, 4.2 |
| NLI check table | 6.2 |
| Rows "No NLI contradiction" and "Mutual entailment only" | 6.3 |
| Blind hand labeling | 6.1 |
| Second judge agreement with the gold labels on the originals | 7.1 |

To rerun the notebook: upload `hw3_experiment.ipynb` to a Kaggle notebook with Internet and the T4 GPU on, run the cells from top to bottom, and restart the session after the install cell if asked. Settings are in Section 1.3 (`mode = 'main'`, 200 validation sentences). Attack results are appended after every sentence and finished sentences are skipped on a re-run, so an interrupted run can be resumed. For a quick test, set `mode='pilot'` and `n_sentences['pilot']` to 3.

Section 5.3 of the notebook regenerates the three `handcheck*.csv` files and overwrites any saved labels. Copy `results_hw3/handcheck_blind.csv` and `handcheck_key.csv` back after running 5.3 and skip 6.1 if you want to reuse my labels. Section 7.1 frees the GPU memory used by Qwen, so run it last.

### Additional outputs not reported in the paper

The script also prints the mean edit ratio and similarity of valid examples (edit-size terciles; the notebook's terciles use `pd.qcut` and can differ by one example), how many TextFooler examples the judge removes and how those transfer, how concentrated the valid examples are across sentences, and the transfer rate by round of success.

## The HW2 run

`results_hw2/` holds the HW2 outputs, where one LLM seed per sentence was shared by all three source classifiers.

```
python reproduce_tables.py --results_dir results_hw2/
```

## Random seeds

| Component | Seed |
|---|---|
| Global (`random`, NumPy, PyTorch) | 42 (`CFG['seed']`) |
| Sentence selection | `RandomState(42)` |
| LLM sampling, HW3 | 42 + sentence id + 100003 x (index of the source classifier + 1), set before each (sentence, source) attack (`seed_per_source=True`) |
| LLM sampling, HW2 | 42 + sentence id, the same for all three sources |
| Bootstrap, per-pair table | `RandomState(0)`, 2000 resamples |
| Bootstrap, pooled and NLI-subset comparisons | `RandomState(1)`, 2000 resamples |
| Bootstrap, judge-removal comparison (script) | `RandomState(2)`, 2000 resamples |
| Bootstrap, unique-text comparison (script) | `RandomState(3)`, 2000 resamples |
| Bootstrap, second-judge comparison (notebook 7.1 and script) | `RandomState(5)`, 2000 resamples |
| Hand-check sample and its shuffle | `random_state=0` |
| Random examples (`random_examples.csv`) | `random_state=0` |

## Design notes and known sources of variation

- **The HW2 run shared the LLM seed across sources.** The first prompt for a sentence does not depend on the source classifier, so the first round of candidates was identical for all three sources, and 22 of the 76 valid HW2 LLM examples had the same text as a valid example on another source. In the HW3 run none of the 64 valid LLM examples does (33 of the 291 valid TextFooler examples still do, because the same word substitutions can be found against different classifiers).
- **TextFooler is deterministic across sessions.** The HW3 notebook did not find the HW2 TextFooler file, so it reran TextFooler; all 600 records match the HW2 run (same texts, success flags, similarities, query counts and target outcomes).
- **LLM sampling is seeded, but results differ between runs.** The pooled conditional LLM rate was 0.421 in the HW2 run and 0.414 in the HW3 run; per-pair LLM rates moved by up to about 0.19. Sampled text can also differ across GPU types and library versions, so `results_hw3/main_llm_v4.jsonl` is the source of truth for every reported number.
- Models and data are not pinned to a revision.
- The clean accuracies, judge agreement on the originals, NLI numbers and the second judge's agreement on the originals come from the notebook, not from the script.
- The hand check is a single annotator's blind labeling of 30 examples per method. `[TODO: confirm every row is labeled; one LLM row was unlabeled in the version I checked]`

## Fresh-machine check

- [ ] `reproduce_tables.py` on a machine without my files: `[TODO: date, OS, Python, pandas, numpy, result]`
- [ ] Notebook in a fresh Kaggle session with `mode = 'pilot'` (installs and runs through Section 5.2): `[TODO: date, result, problems]`

Run the pilot check in a session that does not contain the real results folder, because Section 5.3 writes the hand-check files without a mode prefix.
