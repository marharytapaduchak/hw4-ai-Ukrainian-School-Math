---
title: Homework 4 — Ukrainian School Math
author: Marharyta Paduchak
course: Artificial Intelligence · UCU
date: 2026-12-12
---

## Introduction

The goal of this homework was to improve the ability of small language models to solve Ukrainian school math problems. I worked with Gemma-3-4B-it and MamayLM-4B, compared different prompting strategies, and fine-tuned the better-performing model.

For all experiments, I used the same validation split of 306 problems covering all 29 skills. I created this split using stratified sampling with seed 42. I evaluated the models using exact-match accuracy and normalized their answers to the required format.

## Baseline and prompting experiments

I started with a simple chain-of-thought (CoT) prompt in Ukrainian. MamayLM performed slightly better than Gemma, but both models struggled with arithmetic, rounding, and fractions.

I then experimented with seven prompting strategies (Table 1). For few-shot prompting, I used the model's own correct solutions to training problems as examples.

The best strategy for both models was self-consistency with eight sampled solutions. Instead of relying on a single answer, I selected the most frequent answer across the samples. This improved MamayLM's validation accuracy from 87.58% to 95.10%.

I also analyzed errors across different skills (Tables 4–6). For Gemma with greedy CoT, 35 wrong answers did not match known typical mistakes, while 11 did; with eight samples, the first number dropped to 13. The weakest skills were operations with decimals and powers of ten, division with remainder, LCM, multi-digit addition, and decimal subtraction (50–58%).

Tool use fixed 26 answers but made 43 previously correct answers incorrect, and 29 programs failed to return an answer. Some programs returned the wrong answer format, such as 7/10 instead of 7 or 1422/25 instead of 56.88.

Based on these results, I selected MamayLM for fine-tuning.

## Failed experiments

I encountered two main problems during the experiments.

First, I tried running a Gemma-based model in float16 on a T4 GPU. The model produced meaningless repeated text and solved none of the 306 validation problems correctly. Switching to bfloat16 on an L4 GPU solved this problem.

Second, generation often continued after the final answer. I found a duplicated BOS token and missing explicit stopping conditions. Removing the duplicated token and adding stop token IDs significantly reduced generation time.

Both unsuccessful experiments are preserved in separate notebooks.

## Fine-tuning

I used Qwen3-4B as a teacher model to improve MamayLM. I generated four possible solutions for each training problem and kept solutions with correct final answers.

For unsolved problems, I generated additional solutions using hints and intermediate steps, but never the correct answer. In total, I collected 2,178 solutions covering 1,215 training problems. Validation and test problems were excluded from the training data.

I fine-tuned MamayLM using QLoRA and Unsloth on a Kaggle T4 GPU. I used rank 16, a learning rate of 0.0002, and two training epochs. Training took approximately 36 minutes (Table 3).

After training, I published both the LoRA adapter and the merged model on Hugging Face.

## Final results

Fine-tuning improved greedy validation accuracy from 87.58% to 96.08%. Combining the fine-tuned model with self-consistency increased it further to 97.06%, compared with 95.10% for the best prompting strategy without fine-tuning.

The final model achieved 98.13% on the Kaggle public leaderboard and answered 297 out of 306 validation problems correctly (Table 2).

Some difficulties remained, particularly with rounding, operations involving powers of ten, and GCD. Another limitation is that checking only the final answer during teacher data generation does not guarantee that every reasoning step is correct.

## Reproducibility

The experiments can be reproduced by running notebooks 01–05 in order:

1. `01_baseline_cot.ipynb` — prepare the validation split and evaluate the baseline models.
2. `02_prompting_strategies.ipynb` — compare prompting strategies.
3. `03_teacher_data_qwen3.ipynb` — generate training solutions.
4. `04_lora_sft_kaggle.ipynb` — fine-tune MamayLM.
5. `05_final_eval_finetuned.ipynb` — evaluate the final model and generate submissions.

Table 7 lists the runtime and required inputs for each notebook. Failed runs are stored in `notebooks/failed/`.

The `results/` directory contains validation IDs, experiment logs, per-skill accuracy, training metadata, and the final submission files.

### Published models

- [Merged model](https://huggingface.co/dunno-mrgrt/MamayLM-4B-grade5-math-uk-merged)
- [LoRA adapter](https://huggingface.co/dunno-mrgrt/MamayLM-4B-grade5-math-uk-lora)

### Selected Kaggle submissions

- `submission_MamayLM-4B-grade5-math-uk-merged_cot_sc8.csv`
- `submission_MamayLM-4B-grade5-math-uk-merged_cot.csv`

## Conclusion

Self-consistency was the most effective prompting strategy, while fine-tuning on verified teacher solutions improved accuracy and reduced answer length. Combining these two approaches gave the best overall result.

## References

- [Unsloth](https://github.com/unslothai/unsloth)
- [vLLM](https://github.com/vllm-project/vllm)
- [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B)
- Wang et al. — Self-Consistency Improves Chain of Thought Reasoning in Language Models (2022).
- Chen et al. — Program of Thoughts Prompting (2022).
- Zhang et al. — Automatic Chain of Thought Prompting (2022).

## Appendix

### Table 1. Prompting strategies

| Strategy | Gemma | MamayLM |
|---|---:|---:|
| Zero-shot | 69.61% | 72.22% |
| CoT | 84.97% | 87.58% |
| Few-shot CoT | 93.46% | 91.83% |
| PoT | 79.41% | 16.67% |
| PoT + CoT fallback | 87.25% | 88.56% |
| CoT self-consistency (8) | 93.79% | 95.10% |
| PoT self-consistency (5) | 89.87% | 89.22% |

### Table 2. Final model comparison

| Model | Validation | Kaggle Public |
|---|---:|---:|
| Gemma base, greedy | 84.97% | 84.64%* |
| MamayLM base, greedy | 87.58% | 87.55%* |
| MamayLM base, SC8 | 95.10% | 94.29% |
| Qwen3-4B, greedy | 94.77% | — |
| Fine-tuned MamayLM, greedy | 96.08% | 96.54% |
| **Fine-tuned MamayLM, SC8** | **97.06%** | **98.13%** |

Kaggle scores from earlier baseline runs using the same CoT prompt.
Qwen3-4B is included for reference only. It was used
to generate training solutions, not to produce Kaggle submissions.

### Table 3. Fine-tuning configuration

| Parameter | Value |
|---|---|
| Base model | MamayLM-Gemma-3-4B-IT-v1.0 |
| Teacher model | Qwen3-4B |
| Method | QLoRA SFT |
| Training examples | 2,178 |
| LoRA rank | 16 |
| LoRA alpha | 16 |
| Learning rate | 0.0002 |
| Epochs | 2 |
| Effective batch size | 16 |
| Training time | 36 minutes |
| GPU | NVIDIA T4 |

### Table 4. Accuracy per skill (validation, %), skills below 100% for at least one model

| Skill | n | Gemma CoT | Gemma few-shot | Gemma PoT | Gemma SC8 | Fine-tuned CoT | Fine-tuned SC8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| D-MUL10 · decimals × / : 10, 100, 1000 | 12 | 50 | 67 | 50 | 67 | 67 | 67 |
| N-DIVREM · division with remainder | 12 | 50 | 92 | 50 | 92 | 100 | 100 |
| N-LCM · least common multiple | 9 | 56 | 100 | 100 | 67 | 100 | 100 |
| N-ADD-MULTI · multi-digit addition | 12 | 58 | 92 | 100 | 100 | 92 | 92 |
| D-SUB · decimal subtraction | 12 | 58 | 100 | 25 | 100 | 100 | 100 |
| U-MASS · units of mass | 11 | 64 | 73 | 64 | 73 | 100 | 100 |
| N-ROUND · rounding | 12 | 67 | 100 | 50 | 67 | 67 | 75 |
| N-SUB-MULTI · multi-digit subtraction | 12 | 67 | 67 | 100 | 100 | 100 | 100 |
| D-ADD · decimal addition | 11 | 73 | 82 | 82 | 91 | 100 | 100 |
| F-REDUCE · reducing fractions | 11 | 82 | 82 | 55 | 82 | 91 | 100 |
| N-GCD · greatest common divisor | 10 | 90 | 100 | 70 | 90 | 90 | 90 |
| N-MUL-MULTI · multi-digit multiplication | 12 | 92 | 100 | 100 | 100 | 100 | 100 |
| N-DIV-MULTI · multi-digit division | 12 | 92 | 100 | 100 | 100 | 100 | 100 |
| P-PCT · percentages | 12 | 100 | 100 | 75 | 100 | 92 | 100 |

The other 15 skills: 100% for Gemma CoT and for both fine-tuned variants. Gemma columns: `notebooks/02_prompting_strategies.ipynb`; fine-tuned MamayLM: `notebooks/05_final_eval_finetuned.ipynb`.

### Table 5. Error types (validation, number of problems out of 306)

| Outcome | Gemma zero-shot | Gemma CoT | Gemma few-shot | Gemma PoT | Gemma PoT + fallback | Gemma SC8 | Gemma PoT SC5 | Fine-tuned CoT | Fine-tuned SC8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Correct | 213 | 260 | 286 | 243 | 267 | 287 | 275 | 294 | 297 |
| Other wrong | 87 | 35 | 17 | 31 | 36 | 13 | 27 | 10 | 6 |
| Typical error | 6 | 11 | 3 | 3 | 3 | 6 | 4 | 2 | 3 |
| No answer | 0 | 0 | 0 | 29 | 0 | 0 | 0 | 0 | 0 |

*Typical error* = the wrong answer is one of the answers listed in the problem's `typical_errors`. *No answer* = the generated program crashed or printed no number.

### Table 6. Tool use (PoT) compared with CoT, Gemma

| | Count / example |
|---|---|
| Answers fixed by PoT (CoT wrong, PoT right) | 26 |
| Answers broken by PoT (CoT right, PoT wrong) | 43 |
| Programs that crashed | 29 of 306 |
| Fixed: 54416 : 8 | CoT 6801.75 -> PoT 6802 |
| Fixed: LCM of 15 and 10 | CoT 5 -> PoT 30 |
| Fixed: GCD of 112 and 42 | CoT 20 -> PoT 14 |
| Broken: numerator of 140/200 reduced | CoT 7 -> PoT 7/10 |
| Broken: 5,688 × 10 | CoT 56.88 -> PoT 1422/25 |
| Broken: height from volume 240 and base 30 | CoT 8 -> PoT crashed |

### Table 7. How to run

| Step | Runtime | Needs | Produces |
|---|---|---|---|
| `01_baseline_cot.ipynb` | Colab, L4 GPU (bfloat16) | Drive folder `MyDrive/ucu_hw4/data/` with `train.csv`, `test.csv`, `sample_submission.csv`; Colab secret `HF_TOKEN` with the Gemma licence accepted | `val_ids.csv`, baseline predictions |
| `02_prompting_strategies.ipynb` | Colab, L4 | `val_ids.csv`; run once with `MODEL_NAME` = Gemma, once with MamayLM | `results_log.csv`, per-skill tables, raw outputs |
| `03_teacher_data_qwen3.ipynb` | Colab, L4 | `val_ids.csv` | `sft_train_qwen3.jsonl`, `sft_meta.json` |
| `04_lora_sft_kaggle.ipynb` | Kaggle, T4, Internet on | Kaggle dataset with `sft_train_qwen3.jsonl`, `sft_meta.json`, `val_ids.csv`; competition data (`train.csv`); Kaggle secret `HF_TOKEN` with write access | LoRA adapter and merged model on Hugging Face, `ft_result.json` |
| `05_final_eval_finetuned.ipynb` | Colab, L4 | merged model from Hugging Face; `STRATEGIES = ["cot", "cot_sc8"]`; `TEST_STRATEGY = "cot_sc8"` for the test run | the two submission files |
| Final model inference | vLLM, `dtype="bfloat16"` | prompt starting with a single `<bos>`; `stop_token_ids=[1, 106]`; 8 samples at T = 0.7 with majority vote | answers in the canonical format |

Failed runs are kept in `notebooks/failed/`: `01b_failed_fp16_on_T4.ipynb` and `02b_failed_no_stop_tokens.ipynb`.
