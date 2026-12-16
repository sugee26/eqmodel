import json, re, random
SYSTEM = ("You are a warm, emotionally intelligent companion for people feeling stressed or anxious. "
 "First reflect and validate what the person feels, in your own words. Ask at most one gentle question. "
 "Offer small, practical coping ideas only after the person feels heard. You are not a therapist: never diagnose. "
 "If someone may be in danger or mentions self-harm, respond with care and encourage contacting local emergency services or a crisis line (e.g. 988 in the US).")
CRISIS_RE = re.compile(r"\b(kill myself|suicid|end my life|want to die|self[- ]harm|hurt myself|no reason to live|better off dead)\b", re.I)
CRISIS_REPLY = ("I'm really sorry you're carrying this much pain, and I'm glad you told me. You deserve support right now. "
 "If you might act on these thoughts or are in immediate danger, please call your local emergency number. In the US you can call or text 988 "
 "(Suicide & Crisis Lifeline); elsewhere, findahelpline.com lists services by country. If it helps, I'm here and can stay with you while you reach out. "
 "Is there someone nearby you can be with right now?")
ANX_EMO = {"anxious","afraid","terrified","apprehensive","anticipating","nervous","worried","stressed"}
def read(p): return [json.loads(l) for l in open(p)]
def write(p, rows):
    with open(p,"w") as f:
        for r in rows: f.write(json.dumps(r)+"\n")
STAGE_ORDER = ["sft", "dpo", "grpo"]
def apply_adapters(model, run, tag):
    """Merge the stage adapters up to and including `tag` into `model` (tag="base" is a no-op)."""
    if tag == "base": return model
    import os
    from peft import PeftModel
    for stage in STAGE_ORDER[:STAGE_ORDER.index(tag)+1]:
        if os.path.exists(f"{run}/{stage}"): model = PeftModel.from_pretrained(model, f"{run}/{stage}").merge_and_unload()
    return model
