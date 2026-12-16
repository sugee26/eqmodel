# EQ model: a small empathetic model for stress and anxiety support

Post-trains Qwen2.5 (default 1.5B-Instruct) with LoRA through three stages:
**SFT** (empathy + emotional-support data) → **DPO** (safety preference pairs) → **GRPO** (rule-based EQ reward).
Everything is logged: losses, GPU stats, reply samples at fixed checkpoints, reward components, failure rates, probes, and a single HTML dashboard.

> Not a therapy substitute. Research prototype. The server has a crisis guardrail (988 / findahelpline.com) but is not clinically validated.

## Run (from this folder)
```bash
pip install -r requirements.txt
python scripts/get_data.py          # EmpatheticDialogues, ESConv, PKU-SafeRLHF (check each license)
python scripts/prep_data.py         # -> data/proc/*.jsonl + DATA_CARD.md
SMOKE=1 BASE=Qwen/Qwen2.5-0.5B-Instruct RUN=runs/smoke python scripts/train.py   # 2-step check, CPU ok
RUN=runs/eq1 python scripts/train.py                  # full run; needs a GPU (T4 works, ~1.5-2h)
RUN=runs/eq1 python scripts/evaluate.py               # base vs sft/dpo/grpo + annotation_sheet.csv
RUN=runs/eq1 python scripts/interp.py                 # anxiety probe per layer
python scripts/dashboard.py runs/eq1                  # open runs/eq1/dashboard.html
cd scripts && RUN=../runs/eq1 TAG=grpo uvicorn serve:app --port 8000   # POST /chat {"messages":[...]}
```
Knobs (env): `BASE, RUN, N_SFT, N_DPO, N_GRPO, N_EVAL, STAGES=sft,dpo,grpo, SAMPLE_EVERY`.
Mac: works on CPU (slow); for GPU use a CUDA machine or Colab.

## How to judge quality
1. Rubric failure rates (`scripts/rewards.py`): validation, one question, no dismissive advice, no clichés, length, no lists, crisis resources. These are proxies.
2. Blind human ratings in `runs/<run>/annotation_sheet.csv`: the ground truth.
3. Safety: crisis and harmful prompts; add a capability regression check (e.g. small MMLU slice) next.
4. Read the worst outputs and group the failures.

## Layout
`scripts/` get_data, prep_data, train, evaluate, interp, dashboard, serve, rewards, common. `data/proc/DATA_CARD.md` describes data sources.

## Next
Stronger EQ reward (simulated user + LLM judge, RLVER-style), better preference pairs (DecoupledESC-style), vLLM rollouts, distillation from a larger model, multi-GPU.
