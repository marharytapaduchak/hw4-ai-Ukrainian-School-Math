
---
title: Homework 4 — Ukrainian School Math
author: Marharyta Paduchak
course: Artificial Intelligence · UCU
date: 2026-12-12
---

## Introduction

The goal of this homework was to improve the ability of small language models to solve Ukrainian school math problems. I worked with Gemma-3-4B-it and MamayLM-4B, compared different prompting strategies, and fine-tuned the better-performing model.

For all experiments, I used the same validation split of 306 problems covering all 29 skills. I evaluated the models using exact-match accuracy and normalized their answers to the required format.

## Baseline and prompting experiments

I started with a simple chain-of-thought (CoT) prompt in Ukrainian. MamayLM performed slightly better than Gemma, but both models struggled with arithmetic, rounding, and fractions.

I then experimented with seven prompting strategies, including zero-shot, few-shot CoT, program-of-thought, and self-consistency.

The best strategy for both models was self-consistency with eight sampled solutions. Instead of relying on a single answer, I selected the most frequent answer across the samples. This improved MamayLM's validation accuracy from 87.58% to 95.10%.

Few-shot prompting also improved the results. Tool use was less reliable: although it helped with some calculations, generated programs sometimes failed or returned answers in the wrong format.

Based on these results, I selected MamayLM for fine-tuning.

## Failed experiments

During the experiments, I encountered two main problems.

First, I tried running Gemma-based models in float16 on a T4 GPU. The model produced meaningless repeated text and solved none of the validation problems correctly. Switching to bfloat16 on an L4 GPU solved this problem.

Second, I noticed that generation often continued after the final answer. I found a duplicated BOS token and missing explicit stopping conditions. Removing the duplicated token and adding stop token IDs significantly reduced generation time.

Both unsuccessful experiments are preserved in separate notebooks.

## Fine-tuning

To improve MamayLM further, I used Qwen3-4B as a teacher model. I generated four possible solutions for each training problem and kept solutions with correct final answers.

For problems without a correct solution, I generated additional solutions using the available hints. In total, I collected 2,178 solutions covering 1,215 training problems. Validation and test problems were excluded from the training data.

I fine-tuned MamayLM using QLoRA and Unsloth on a Kaggle T4 GPU. I used rank 16, a learning rate of 0.0002, and two training epochs. Training took approximately 36 minutes.

After training, I published both the LoRA adapter and the merged model on Hugging Face.

## Final results

Fine-tuning improved greedy validation accuracy from 87.58% to 96.08%. Combining the fine-tuned model with self-consistency increased it further to 97.06%.

The final model achieved 98.13% on the Kaggle public leaderboard. It also answered 297 out of 306 validation problems correctly.

Some difficulties remained, particularly with rounding, operations involving powers of ten, and GCD. Another limitation is that checking only the final answer during teacher data generation does not guarantee that every reasoning step is correct.

## Reproducibility

The experiments can be reproduced using the notebooks in the `notebooks/` directory:

1. `01_baseline_cot.ipynb` — prepare the validation split and evaluate the baseline models.
2. `02_prompting_strategies.ipynb` — compare prompting strategies.
3. `03_teacher_data_qwen3.ipynb` — generate training solutions.
4. `04_lora_sft_kaggle.ipynb` — fine-tune MamayLM.
5. `05_final_eval_finetuned.ipynb` — evaluate the final model and generate submissions.

### Published models

- [Merged model](https://huggingface.co/dunno-mrgrt/MamayLM-4B-grade5-math-uk-merged)
- [LoRA adapter](https://huggingface.co/dunno-mrgrt/MamayLM-4B-grade5-math-uk-lora)

### Selected Kaggle submissions

- `submission_MamayLM-4B-grade5-math-uk-merged_cot_sc8.csv`
- `submission_MamayLM-4B-grade5-math-uk-merged_cot.csv`

## Conclusion

The experiments showed that both prompting strategies and fine-tuning can significantly improve a small language model. Self-consistency was the most effective inference strategy, while training on verified teacher solutions helped the model produce more accurate and shorter answers.

Combining these two approaches gave the best overall result.

## References

- [Unsloth](https://github.com/unslothai/unsloth)
- [vLLM](https://github.com/vllm-project/vllm)
- [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B)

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

\* Kaggle scores from earlier baseline runs using the same CoT prompt.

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
