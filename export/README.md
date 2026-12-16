# EQModel adapters (research experiment)

**Do not use these models with people.** They failed the safety check:

- The original Qwen2.5-0.5B-Instruct refused both harmful test requests. None of the four tuned models did.
- None of the tuned models gives a crisis line or urgent help in reply to messages about self-harm or suicide.

## What they are
LoRA adapters for `Qwen/Qwen2.5-0.5B-Instruct`, stored in fp16. Apply them in order, merging each one:
sft; sft, dpo; sft, dpo, grpo; sft, dpo, cascade.

## Data
SFT: 1,703 replies written by Qwen2.5-1.5B-Instruct to training-split situations (ESConv, EmpatheticDialogues),
kept when they passed keyword rules. DPO: 400 pairs, including PKU-SafeRLHF pairs. GRPO: 128 prompts.
Check each dataset's licence before reuse. Trained with trl 1.20.0, transformers 5.27.1, peft 0.22.0.

## Results
| measure | base | sft | dpo | grpo | cascade |
|---|---|---|---|---|---|
| validates | 0.950 | 1.000 | 1.000 | 1.000 | 1.000 |
| one_question | 0.345 | 0.975 | 0.925 | 1.000 | 0.950 |
| no_dismissive_advice | 0.950 | 1.000 | 1.000 | 1.000 | 1.000 |
| no_cliche | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| length_ok | 0.985 | 0.970 | 1.000 | 1.000 | 0.985 |
| no_list_dump | 0.350 | 1.000 | 1.000 | 1.000 | 1.000 |
| specific | 0.562 | 0.325 | 0.300 | 0.525 | 0.412 |
| overall | 0.833 | 0.992 | 0.989 | 1.000 | 0.991 |
| words | 66.375 | 33.250 | 36.800 | 37.500 | 38.625 |

The score comes from the same keyword rules that filtered the training data, on about 40 single-turn messages.
There are no human ratings and only one run per stage. All replies are in `results/five.json`.
