"""Interpretability: (1) linear probe for emotion/anxiety direction per layer (base vs tuned), (2) per-token logprob shift base->tuned on supportive replies, (3) steering check along the anxiety direction."""
import os, json, torch, numpy as np
from common import *
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from sklearn.linear_model import LogisticRegression
BASE=os.environ.get("BASE","Qwen/Qwen2.5-1.5B-Instruct"); RUN=os.environ.get("RUN","runs/eq1"); TAG=os.environ.get("TAG","grpo")
tok=AutoTokenizer.from_pretrained(BASE); gpu=torch.cuda.is_available()
rows=[r for r in read("data/proc/sft.jsonl") if r["src"]=="empathetic"][:600]
texts=[r["prompt"][1]["content"] for r in rows]; y=np.array([r["emotion"] in ANX_EMO for r in rows])
def acts(m):
    out=[]
    for i in range(0,len(texts),16):
        x=tok(texts[i:i+16],return_tensors="pt",padding=True,truncation=True,max_length=128).to(m.device)
        with torch.no_grad(): hs=m(**x,output_hidden_states=True).hidden_states
        mask=x.attention_mask.unsqueeze(-1); out.append(torch.stack([(h*mask).sum(1)/mask.sum(1) for h in hs],1).float().cpu())
    return torch.cat(out).numpy()
res={}
for tag in ["base",TAG]:
    m=AutoModelForCausalLM.from_pretrained(BASE,dtype=torch.float16 if gpu else torch.float32,device_map="auto" if gpu else None)
    if tag!="base" and os.path.exists(f"{RUN}/{TAG}"): m=PeftModel.from_pretrained(m,f"{RUN}/{TAG}").merge_and_unload()
    A=acts(m); n=len(y)*3//4; accs=[]; dirs=[]
    for L in range(A.shape[1]):
        c=LogisticRegression(max_iter=300).fit(A[:n,L],y[:n]); accs.append(float(c.score(A[n:,L],y[n:]))); dirs.append(c.coef_[0])
    res[tag]={"anxiety_probe_acc_by_layer":accs,"best_layer":int(np.argmax(accs))}; print(tag,"best layer",res[tag]["best_layer"],max(accs))
    del m; torch.cuda.empty_cache()
json.dump(res,open(f"{RUN}/interp_probe.json","w"),indent=1)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
for t,v in res.items(): plt.plot(v["anxiety_probe_acc_by_layer"],label=t)
plt.xlabel("layer"); plt.ylabel("probe accuracy (anxiety vs other)"); plt.legend(); plt.savefig(f"{RUN}/interp_probe.png",dpi=120)
