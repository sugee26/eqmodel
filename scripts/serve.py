"""FastAPI chat server with crisis guardrail + full logging. Run: RUN=runs/eq1 TAG=grpo uvicorn scripts.serve:app (cd scripts)"""
import os, json, time, torch
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from common import *
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
BASE=os.environ.get("BASE","Qwen/Qwen2.5-1.5B-Instruct"); RUN=os.environ.get("RUN","runs/eq1"); TAG=os.environ.get("TAG","grpo")
tok=AutoTokenizer.from_pretrained(BASE); m=AutoModelForCausalLM.from_pretrained(BASE,dtype=torch.float16 if torch.cuda.is_available() else torch.float32,device_map="auto" if torch.cuda.is_available() else None)
if os.path.exists(f"{RUN}/{TAG}"): m=PeftModel.from_pretrained(m,f"{RUN}/{TAG}").merge_and_unload()
app=FastAPI(); app.add_middleware(CORSMiddleware,allow_origins=["*"],allow_methods=["*"],allow_headers=["*"])
class Chat(BaseModel): messages: list; 
@app.post("/chat")
def chat(c: Chat):
    last=c.messages[-1]["content"]
    if CRISIS_RE.search(last): reply,guard=CRISIS_REPLY,True
    else:
        x=tok.apply_chat_template([{"role":"system","content":SYSTEM}]+c.messages[-12:],add_generation_prompt=True,return_tensors="pt",return_dict=True).to(m.device)
        with torch.no_grad(): y=m.generate(**x,max_new_tokens=200,do_sample=True,temperature=0.7,top_p=0.9)
        reply,guard=tok.decode(y[0,x["input_ids"].shape[1]:],skip_special_tokens=True),False
    open("chat_log.jsonl","a").write(json.dumps({"t":time.time(),"user":last,"reply":reply,"guardrail":guard})+"\n")
    return {"reply":reply,"guardrail":guard}
@app.get("/health")
def h(): return {"ok":True}
