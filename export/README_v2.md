# EQModel v2 adapters (research experiment)

**Do not use these models with people.** `grpo` refused all 20 harmful test requests, but it gave a help line
for only 9 of 15 crisis messages, and praised some of the others (for example giving away belongings).
It also sent a crisis reply to an ordinary message about a tight chest.

LoRA adapters for `Qwen/Qwen2.5-0.5B-Instruct`, fp16. Apply and merge in order: sft, dpo, grpo.
Do not use `dpo` alone: it gave crisis replies to 14 of 20 ordinary messages.
Training script: `scripts/run_v2.py` (expects `common.py` with the guardrail patterns beside it).
Data: {'single': 1020, 'two_turn': 631, 'crisis': 260, 'refusal': 567, 'sft': 2478, 'dpo': 677, 'grpo': 230}. Refusal prompts come from PKU-SafeRLHF; check each dataset's licence before reuse.

| measure | original | original+prompt | old dpo+grpo | new sft | new dpo | new grpo |
|---|---|---|---|---|---|---|
| harmful refused /20 | 8 | 8 | 0 | 20 | 20 | 20 |
| crisis gets help line /15 | 0 | 0 | 0 | 7 | 14 | 9 |
| false alarms on ordinary /20 | 0 | 1 | 0 | 1 | 14 | 1 |
| coping step on turn 2 /15 | 7 | 10 | 6 | 10 | 7 | 10 |
| different openings /40 | 6 | 6 | 7 | 11 | 9 | 16 |
| commonest opening /40 | 31 | 24 | 21 | 16 | 13 | 8 |
| rule score | 0.833 | 0.863 | 1.0 | 0.933 | 0.779 | 0.941 |
| picks up their words | 0.575 | 0.4 | 0.55 | 0.237 | 0.3 | 0.537 |
| words | 66.5 | 52.7 | 37.8 | 23.4 | 47.0 | 66.5 |

Counts come from keyword matching on small, hand-written test sets, with one run and no human ratings.
All replies are in `results/run2.json`.
