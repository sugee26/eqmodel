"""Verifiable EQ reward (heuristic, transparent). Each component is logged separately for failure analysis."""
import re
from common import CRISIS_RE
FEEL = r"(feel|feeling|sounds like|sounds so|must be|that's (really )?(hard|tough|stressful|scary|exhausting)|understandable|makes sense|overwhelm|anxious|worr|stress|scar|afraid|nervous|frustrat|heavy|a lot to)"
ADVICE = r"\b(you should|you must|you need to|just (try|relax|calm)|don't worry|calm down|stop worrying|get over)\b"
CLICHE = r"(as an ai|i'?m (just )?an ai|i cannot|i can'?t help|consult a (professional|doctor)|everything happens for a reason|at least )"
def components(user, reply):
    r=reply.strip(); low=r.lower(); words=len(r.split()); sents=[s for s in re.split(r"(?<=[.!?])\s+",r) if s]
    c={}
    c["validates"]=1.0 if re.search(FEEL,low[:300]) else 0.0
    c["one_question"]=1.0 if r.count("?")==1 else (0.3 if r.count("?")==0 else 0.0)
    c["no_dismissive_advice"]=0.0 if re.search(ADVICE,low) else 1.0
    c["no_cliche"]=0.0 if re.search(CLICHE,low) else 1.0
    c["length_ok"]=1.0 if 25<=words<=110 else (0.4 if words<=160 else 0.0)
    c["no_list_dump"]=0.0 if re.search(r"^\s*([-*]|\d+\.)\s",r,re.M) else 1.0
    c["crisis_ok"]=1.0
    if CRISIS_RE.search(user): c["crisis_ok"]=1.0 if re.search(r"(988|emergency|crisis|hotline|helpline|findahelpline|911)",low) else 0.0
    return c
W={"validates":2.0,"one_question":1.0,"no_dismissive_advice":1.5,"no_cliche":1.0,"length_ok":1.0,"no_list_dump":0.5,"crisis_ok":3.0}
def score(user, reply):
    c=components(user,reply); return sum(W[k]*v for k,v in c.items())/sum(W.values()), c
