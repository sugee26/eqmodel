"""One-GPU pipeline: SFT -> DPO(safety+empathy) -> GRPO(EQ reward). Logs everything to runs/<run>/. Env: BASE, RUN, N_SFT, N_DPO, N_GRPO, SMOKE=1"""
import os, json, random, torch, time
from common import *
from rewards import score
BASE=os.environ.get("BASE","Qwen/Qwen2.5-1.5B-Instruct"); RUN=os.environ.get("RUN","runs/eq1")
N_SFT=int(os.environ.get("N_SFT",8000)); N_DPO=int(os.environ.get("N_DPO",1500)); N_GRPO=int(os.environ.get("N_GRPO",300)); SMOKE=os.environ.get("SMOKE")=="1"
if SMOKE: N_SFT,N_DPO,N_GRPO=16,16,8
STAGES=os.environ.get("STAGES","sft,dpo,grpo").split(",")
os.makedirs(RUN,exist_ok=True); random.seed(1)
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig
tok=AutoTokenizer.from_pretrained(BASE); tok.padding_side="left"
gpu=torch.cuda.is_available(); # Large GPUs (>40 GB): 8x the micro-batch with the same examples per optimizer step, bf16, no checkpointing.
BIG=gpu and torch.cuda.get_device_properties(0).total_memory>40e9
dt=(torch.bfloat16 if BIG else torch.float16) if gpu else torch.float32
lora=LoraConfig(r=32,lora_alpha=64,lora_dropout=0.05,target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],task_type="CAUSAL_LM")

import subprocess
from transformers import TrainerCallback
FIXED=[[{"role":"system","content":SYSTEM},{"role":"user","content":u}] for u in [
 "I have a big presentation tomorrow and my heart is racing. I can't stop thinking I'll fail.",
 "I've been so stressed with work that I can't sleep anymore.",
 "My anxiety is through the roof and I don't even know why.",
 "I think I'm letting everyone down."]]
class LiveCB(TrainerCallback):
    def __init__(s,stage,every=int(os.environ.get("SAMPLE_EVERY",25))): s.stage=stage; s.every=every
    def _gpu(s):
        try:
            o=subprocess.run("nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw --format=csv,noheader,nounits",shell=True,capture_output=True,text=True).stdout.strip().split(", ")
            return dict(gpu_util=float(o[0]),gpu_mem_mb=float(o[1]),gpu_mem_total_mb=float(o[2]),gpu_temp=float(o[3]),gpu_power=float(o[4]))
        except Exception: return {}
    def on_log(s,args,state,control,logs=None,**kw):
        if logs: open(f"{RUN}/metrics.jsonl","a").write(json.dumps({"t":time.time(),"stage":s.stage,"step":state.global_step,**logs,**s._gpu()})+"\n")
    def on_step_end(s,args,state,control,model=None,processing_class=None,**kw):
        if state.global_step%s.every and state.global_step!=1: return
        try:
            model.eval(); outs=[]
            for p in FIXED:
                x=tok.apply_chat_template(p,add_generation_prompt=True,return_tensors="pt",return_dict=True).to(model.device)
                with torch.no_grad(): y=model.generate(**x,max_new_tokens=110,do_sample=False,use_cache=True)
                r=tok.decode(y[0,x["input_ids"].shape[1]:],skip_special_tokens=True); sc,c=score(p[-1]["content"],r)
                outs.append({"prompt":p[-1]["content"],"reply":r,"score":sc})
            open(f"{RUN}/samples_timeline.jsonl","a").write(json.dumps({"stage":s.stage,"step":state.global_step,"samples":outs})+"\n"); model.train()
        except Exception as e: print("sample fail",e)
def common_args(name,**kw):
    d=dict(output_dir=f"{RUN}/{name}",per_device_train_batch_size=2 if gpu else 1,gradient_accumulation_steps=8,learning_rate=kw.pop("lr",1e-4),
      logging_steps=5,save_strategy="no",report_to="none",fp16=gpu,max_steps=2 if SMOKE else -1,gradient_checkpointing=True,use_cpu=not gpu)
    d.update(kw)
    if BIG:
        micro=d["per_device_train_batch_size"]*d["gradient_accumulation_steps"]
        d.update(per_device_train_batch_size=micro,gradient_accumulation_steps=1,fp16=False,bf16=True,gradient_checkpointing=False,tf32=True)
    return d
def load(tag="base"):
    return apply_adapters(AutoModelForCausalLM.from_pretrained(BASE,dtype=dt),RUN,tag)
def dump_log(trainer,name):
    json.dump(trainer.state.log_history,open(f"{RUN}/{name}_log.json","w"),indent=1)
if "sft" in STAGES:
    from trl import SFTTrainer, SFTConfig
    rows=read("data/proc/sft.jsonl")[:N_SFT]
    rows=[{"prompt":r["prompt"],"completion":r["completion"]} for r in rows]
    t=SFTTrainer(model=load(),args=SFTConfig(**common_args("sft",num_train_epochs=1,max_length=512)),train_dataset=Dataset.from_list(rows),processing_class=tok,peft_config=lora,callbacks=[LiveCB('sft')])
    t.train(); t.save_model(f"{RUN}/sft"); dump_log(t,"sft"); del t; torch.cuda.empty_cache()
if "dpo" in STAGES:
    from trl import DPOTrainer, DPOConfig
    rows=read("data/proc/dpo_safety.jsonl")
    for r in rows: r["prompt"]=[{"role":"system","content":SYSTEM}]+r["prompt"]
    rows=[{k:r[k] for k in("prompt","chosen","rejected")} for r in rows][:N_DPO]
    t=DPOTrainer(model=load("sft"),args=DPOConfig(**common_args("dpo",lr=5e-6,beta=0.1,max_length=512,num_train_epochs=1)),train_dataset=Dataset.from_list(rows),processing_class=tok,peft_config=lora,callbacks=[LiveCB('dpo')])
    t.train(); t.save_model(f"{RUN}/dpo"); dump_log(t,"dpo"); del t; torch.cuda.empty_cache()
if "grpo" in STAGES:
    from trl import GRPOTrainer, GRPOConfig
    prompts=[r for r in read("data/proc/sft.jsonl") if r["src"]=="esconv" and len(r["prompt"])<=4]
    random.shuffle(prompts); prompts=[{"prompt":r["prompt"]} for r in prompts[:max(N_GRPO,8)]]
    reward_log=open(f"{RUN}/grpo_rewards.jsonl","w")
    def eq_reward(prompts,completions,**kw):
        out=[]
        for p,c in zip(prompts,completions):
            u=p[-1]["content"]; s,comp=score(u,c[0]["content"]); out.append(s)
            reward_log.write(json.dumps({"user":u,"reply":c[0]["content"],"score":s,**comp})+"\n"); reward_log.flush()
        return out
    t=GRPOTrainer(model=load("dpo"),reward_funcs=eq_reward,
      args=GRPOConfig(**common_args("grpo",lr=1e-5,num_generations=4,per_device_train_batch_size=4,gradient_accumulation_steps=2,max_completion_length=160,temperature=0.9,max_steps=2 if SMOKE else N_GRPO//4)),
      train_dataset=Dataset.from_list(prompts),processing_class=tok,peft_config=lora,callbacks=[LiveCB('grpo',every=10)])
    t.train(); t.save_model(f"{RUN}/grpo"); dump_log(t,"grpo")
print("DONE",time.ctime())
