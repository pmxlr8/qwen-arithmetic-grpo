# Teaching a small language model to do arithmetic

NYU Deep Learning, Fall 2026 · Project 2 · Team DoDo2

Our two selected entries both scored **0.98888** (178/180) on the public portion of the [class competition](https://www.kaggle.com/competitions/nyu-dl-f26-project-2). They were trained and scored independently. On the 420 private questions, Units scored **0.99047** (416/420) and Early scored **0.98809** (415/420). The team placed 44th of 75 on the private leaderboard.

| Final | Kaggle ID | Checkpoint | Predictions | Run record | Fresh verification |
|---|---:|---|---|---|---|
| Units | 59824731 | [Step 20](adapter/) | [CSV](submission.csv) | [Metadata](run.json) | `bash replay.sh` |
| Early | 59801624 | [Step 90](early/adapter/) | [CSV](early/submission.csv) | [Metadata](early/run.json) | `bash replay_early.sh` |

Both use the identical [inference script](src/predict.py) and fixed `working` prompt. The [executed notebook](verification.ipynb) reproduces the report's comparisons and [training curves](figures/reward.png) from archived outputs.

## Reproduce both submissions

Start at the repository root on one NVIDIA Tesla T4 with CUDA-enabled PyTorch. The model loader needs network access to Qwen/Qwen2.5-0.5B-Instruct or a populated Hugging Face cache. Copy the unmodified course files into `data/train.csv`, `data/validation.csv` and `data/test.csv`. Leave the originals in that directory. They are excluded from version control.

```bash
python -m pip install -r requirements.txt
python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())"
bash replay.sh
bash replay_early.sh
```

Each script loads the corresponding included adapter for validation and test inference, prints the parameter count and validation accuracy by difficulty, and compares the new test CSV byte for byte with the scored file. Replay writes to `replay/` and makes no Kaggle submission. Each script sets **`--prompt working`** explicitly. Running the prediction script with its default prompt changes the experiment. Use the same GPU type, batch size of 50, precision and library versions to minimize numerical differences.

We ran both scripts in a fresh Kaggle session on one Tesla T4. All four regenerated CSV files (validation and test for each entry) matched the originals byte for byte. The [replay record](metrics/gpu_replay.json) lists the library versions and file hashes, and the [replay output](metrics/gpu_replay/) shows the printed parameter count and validation accuracy.

The [executed notebook](verification.ipynb) is a separate check using saved outputs. It counts LoRA parameters from the checkpoint, verifies the 600 test IDs and file hash, re-parses validation completions, checks the baselines and reserved questions, plots training curves and shows a success and a failure. It scores the saved SFT predictions row by row and checks them against the training logs. To rerun these checks on CPU, install Jupyter and Matplotlib in the notebook environment and open the notebook from this directory.

```bash
python -m pip install jupyter 'matplotlib>=3.7'
jupyter notebook verification.ipynb
```

## Validation and training

Each difficulty has 100 questions. Times are the recorded training stages on a single Tesla T4, including GRPO evaluation callbacks. They exclude queuing, model loading and separate prediction jobs.

| Model | Correct / 300 | Easy | Medium | Hard | Trainable | Training min |
|---|---:|---:|---:|---:|---:|---:|
| Frozen, starter prompt | 140 | 95 | 42 | 3 | 0 | — |
| Starter GRPO | 141 | 96 | 43 | 2 | 540,672 | 4.41 |
| Units, supervised only | 298 | 100 | 99 | 99 | 884,736 | 3.79 |
| **Units, supervised + GRPO** | **299** | **100** | **100** | **99** | **884,736** | **14.17** |
| FlipUnits, supervised only | 299 | 100 | 100 | 99 | 884,736 | 3.78 |
| FlipUnits, supervised + GRPO | 298 | 100 | 100 | 98 | 884,736 | 13.99 |
| Early, supervised only | 297 | 100 | 100 | 97 | 884,736 | 4.21 |
| Early, supervised + GRPO | 297 | 100 | 100 | 97 | 884,736 | 16.93 |

The starter pair uses the supplied script and its 64-token limit. Several settings change between that baseline and Units. To isolate the additional effect of GRPO within Units, compare the third and fourth rows. The net change was one more correct medium answer. GRPO cost about 10.38 extra minutes. On FlipUnits the net change was one fewer correct hard answer. These small differences come from one seed.

### Training commands

Run any of these independently after environment setup. The original `adapter/` and `submission.csv` remain unchanged.

```bash
bash baseline.sh   # frozen model and supplied 150-step GRPO run, seed 42
bash train.sh      # Units, seed 71
bash control.sh    # FlipUnits, seed 71
bash train_early.sh # Early, seed 71
```

Baseline results go to `comparison_output/`. The other scripts save SFT metrics in `train_output/warm_<method>/stats.json`, select a GRPO checkpoint under `train_output/product_<method>/best_adapter/` and evaluate the new model. A new stochastic training run can select a different checkpoint. To generate a separate CSV with the newly trained Units model, run

```bash
python src/predict.py --prompt working --adapter train_output/product_units/best_adapter --data data/test.csv --out train_output/new_units.csv
```

### Units and FlipUnits

1. Freeze Qwen2.5-0.5B-Instruct. Fit rank-8 LoRA with alpha 16 on query, value and output projections. Reserve 200 of the 1,800 original training questions using seed 2513. Both methods use the same remaining 1,600 for optimization.
2. Teach short worked responses on the supplied training rows. The [training formatter](src/train_working.py) builds each SFT target from one training row. It computes the intermediate values with Python arithmetic from the training expression and copies the provided answer to the final line. It runs only to build SFT data and is never imported at inference. For a two-digit product followed by subtraction, Units splits the right factor, subtracts from the ones product and adds the scaled tens product. FlipUnits changes just the factor being split. Both use the same fixed prompt. Train for two epochs, learning rate 0.0001, batch 16, microbatch 4, with three copies of each long product per epoch.
3. Run 100 steps of GRPO, group size 8, batch 16, temperature 1.25, 10 warmup steps and a cosine schedule with peak learning rate 0.000012 and zero KL coefficient. Long products have weight 9. The supplied reward gives 1 for a correct answer, 0.1 for a well-formatted wrong answer and 0 for invalid formatting. If every sampled answer gets the same reward, the group contributes no relative reward signal.
4. Evaluate every 20 steps. Require a GRPO update, choose by validation accuracy, use fitted training product accuracy to break ties and keep the earlier step on an exact tie. Both runs selected step 20. Units scored 194/200 on the reserve (94/100 long products) and FlipUnits scored 193/200 (93/100). These 200 examples helped compare methods, so they also count as development data.
5. At inference the model gets one fixed zero-shot prompt and generates once, greedily, for up to 128 tokens. The unchanged [course parser](src/reward.py) extracts the final integer. The response formatter runs only during supervised training. No calculator, answer lookup or postprocessing corrects predictions.

### Early and the second final

Early moves the subtraction to the tens product before adding the ones product. Its SFT settings match Units. Its GRPO run uses 120 steps, temperature 1.15, a peak learning rate of 0.000015 and evaluations every 30 updates. It kept step 90. Early also solved 194/200 reserved questions, with 95/100 products and 99/100 others. Each finalist solved four reserved questions missed by the other. The different GRPO schedule makes Early an alternative design. Use Units versus FlipUnits for the controlled experiment.

![GRPO reward and validation accuracy for both finalists](figures/reward.png)

## Earlier GRPO-only runs

Section 4 of the report describes the runs before the SFT warm start. They used GRPO alone with a fixed few-shot prompt, rank-8 LoRA on query, value and output projections, and all 1,800 training rows. The prompts are in [src/common.py](src/common.py). `chat` gives seven worked examples as earlier chat turns, and `chat_bal` changes two of them so that half of the example subtractions need no borrow.

| Prompt | Training | Validation / 300 | Public / 180 |
|---|---|---:|---:|
| `shots` (examples in one message) | GRPO, 2 stages | 285 | 171 |
| `chat` | none (frozen) | 281 | — |
| `chat` | GRPO, 2 stages | 298 | 174 |
| `chat_bal` | product curriculum on the previous adapter | 298 | 175 |

The two-stage `chat` run used these commands, run from the repository root with the course CSVs in `data/`:

```bash
python src/grpo.py --prompt chat --steps 300 --lr 3e-5 --hard_weight 2 --eval_every 25 --out train_output/grpo1_c
python src/rft_sample.py --prompt chat --adapter train_output/grpo1_c/best_adapter --n 8 --temperature 0.8 --seed 3 --out train_output/ra_c.jsonl
python src/grpo.py --prompt chat --init_adapter train_output/grpo1_c/best_adapter --drop_solved train_output/ra_c.jsonl --steps 300 --G 16 --lr 1e-5 --eval_every 25 --out train_output/grpo2_c
```

The first stage repeats hard questions twice. The sampling step draws eight completions per training question, and the second stage drops the questions whose eight completions were all correct. These runs show that GRPO cannot reinforce a procedure the model never samples: with `shots`, none of 2,400 sampled long-product completions wrote both partial products.

## Secondary experiment on adapter placement

Run `bash placement.sh` for the four combinations in the sensitivity study, or `bash placement.sh units qv` for a single configuration. All four use seed 113 and 80 GRPO steps with a peak learning rate of 0.000009. The query/value adapter has rank 12 and alpha 24. The query/value/output adapter uses rank 8 and alpha 16. This compares two allocations of the parameter budget. Rank and placement both change.

The [recorded logs and predictions](metrics/placement/) support the secondary table in the notebook. Validation scores clustered between 297 and 299 out of 300 even though accuracy across 100 reserved products ranged from 83 to 92. These models are diagnostic runs only.

## Files and checks

- The root CSV and `early/submission.csv` retain the original CSV line endings. Git preserves these bytes through `.gitattributes`.
- `metrics/` stores validation and reserve predictions, selected examples, recorded training statistics and [selected entry IDs](metrics/finals.json). Paths beginning with `/kaggle/working` in the logs record where training ran. The shell scripts use relative paths.
- `python -B src/reward.py` runs the starter parser tests. With the course training CSV in place, `python -B src/score_reserve.py metrics/reserve_units.csv` scores the reserved predictions.
- Run `python -B verify_artifacts.py` without the course data or GPU to verify both adapters, file hashes and the number of submitted rows.

## Sources

The assignment, data, baseline, answer parser and reward come from the NYU Deep Learning Fall 2026 Project 2 starter materials. The model is [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct). We use [PEFT](https://github.com/huggingface/peft) for [LoRA](https://arxiv.org/abs/2106.09685) and [TRL](https://github.com/huggingface/trl) for [GRPO](https://arxiv.org/abs/2402.03300).
