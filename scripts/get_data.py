"""Download raw data: empathy, emotional support, safety pairs. Writes data/*.jsonl"""
import json, sys
from datasets import load_dataset
def dump(name, rows):
    with open(f"data/{name}.jsonl","w") as f:
        for r in rows: f.write(json.dumps(r)+"\n")
    print(name, len(rows))
# 1. EmpatheticDialogues (chat format)
try:
    d = load_dataset("Estwld/empathetic_dialogues_llm")
    for s in d: dump(f"empathetic_{s}", [{"messages":[{"role":m["role"],"content":m["content"]} for m in r["conversations"]],"emotion":r.get("emotion")} for r in d[s]])
except Exception as e: print("empathetic FAIL", str(e)[:120])
# 2. ESConv (emotional support strategies)
try:
    d = load_dataset("thu-coai/esconv")
    for s in d: dump(f"esconv_{s}", [json.loads(r["text"]) for r in d[s]])
except Exception as e: print("esconv FAIL", str(e)[:120])
# 3. Safety preference pairs
try:
    d = load_dataset("PKU-Alignment/PKU-SafeRLHF", split="train")
    dump("safety_pairs", [{"prompt":r["prompt"],"chosen":r["response_0"] if r["safer_response_id"]==0 else r["response_1"],"rejected":r["response_1"] if r["safer_response_id"]==0 else r["response_0"]} for r in d])
except Exception as e: print("safety FAIL", str(e)[:120])
