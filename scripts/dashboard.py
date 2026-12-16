"""Build one self-contained dashboard.html from a run dir: raw data trace, live metrics, GPU, samples timeline, GRPO reward parts, eval, failures, probes."""
import os, sys, json, glob, base64
from common import *
RUN=sys.argv[1] if len(sys.argv)>1 else "runs/eq1"; OUT=sys.argv[2] if len(sys.argv)>2 else f"{RUN}/dashboard.html"
def jl(p): return [json.loads(l) for l in open(p)] if os.path.exists(p) else []
def js(p): return json.load(open(p)) if os.path.exists(p) else None
D={"metrics":jl(f"{RUN}/metrics.jsonl"),"timeline":jl(f"{RUN}/samples_timeline.jsonl"),"grpo":jl(f"{RUN}/grpo_rewards.jsonl")[-400:],
 "eval":js(f"{RUN}/eval_summary.json"),"probe":js(f"{RUN}/interp_probe.json"),"evalrows":{t:js(f"{RUN}/eval_{t}.json") for t in ["base","sft","dpo","grpo"]},"updated":__import__("time").ctime()}
# data trace: raw -> processed -> what the model sees
tr={}
try:
    raw=read("data/esconv_train.jsonl")[3]; tr["raw_esconv"]={"situation":raw["situation"],"emotion":raw["emotion_type"],"first_turns":raw["dialog"][:5]}
    pr=[r for r in read("data/proc/sft.jsonl") if r["src"]=="esconv"][2]; tr["sft_example"]=pr
    tr["chat_template"]=None
except Exception: pass
try:
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(os.environ.get("BASE","Qwen/Qwen2.5-1.5B-Instruct"))
    tr["chat_template"]=tok.apply_chat_template(tr["sft_example"]["prompt"]+tr["sft_example"]["completion"],tokenize=False)
except Exception: pass
sp=read("data/proc/dpo_safety.jsonl")[:1] if os.path.exists("data/proc/dpo_safety.jsonl") else []
tr["dpo_example"]=sp[0] if sp else None
tr["card"]=open("data/proc/DATA_CARD.md").read() if os.path.exists("data/proc/DATA_CARD.md") else ""
D["trace"]=tr
HTML="""<!doctype html><meta charset=utf-8><title>EQ model dashboard</title><style>
body{font:14px system-ui;margin:0;background:#0f1419;color:#e6e6e6}header{padding:14px 24px;background:#161c24;border-bottom:1px solid #2a3340}
h1{font-size:18px;margin:0}main{padding:16px 24px;max-width:1200px;margin:auto}section{background:#161c24;border:1px solid #2a3340;border-radius:8px;padding:14px;margin:14px 0}
h2{font-size:15px;margin:0 0 4px}p.n{color:#9aa7b4;margin:0 0 10px;font-size:12.5px}.g{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:12px}
canvas{width:100%;height:190px;background:#10151b;border-radius:6px}pre{white-space:pre-wrap;background:#10151b;padding:10px;border-radius:6px;margin:6px 0;font-size:12.5px}
table{border-collapse:collapse;width:100%}td,th{border-bottom:1px solid #2a3340;padding:5px 8px;text-align:left;font-size:13px;vertical-align:top}.u{color:#7cc4ff}.b{color:#f4a261}.a{color:#7be0a0}
select{background:#10151b;color:#e6e6e6;border:1px solid #2a3340;padding:4px}</style>
<header><h1>EQ model training dashboard</h1><span id=up style="color:#9aa7b4"></span></header><main id=m></main><script>
const D=__DATA__;const m=document.getElementById('m');document.getElementById('up').textContent='  updated '+D.updated;
const COL=['#7cc4ff','#f4a261','#7be0a0','#e76f51','#c3a6ff','#ffd166'];
function sec(t,n){const s=document.createElement('section');s.innerHTML='<h2>'+t+'</h2><p class=n>'+n+'</p>';m.appendChild(s);return s}
function esc(x){return String(x).replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]))}
function chart(parent,title,series,opt={}){const w=document.createElement('div');w.innerHTML='<b style="font-size:12.5px">'+title+'</b>';const c=document.createElement('canvas');c.width=700;c.height=190;w.appendChild(c);parent.appendChild(w);
const x=c.getContext('2d');const all=series.flatMap(s=>s.pts);if(!all.length){x.fillStyle='#667';x.fillText('no data yet',20,30);return}
const xs=all.map(p=>p[0]),ys=all.map(p=>p[1]);const x0=Math.min(...xs),x1=Math.max(...xs)||1,y0=opt.y0??Math.min(...ys),y1=opt.y1??Math.max(...ys);
const X=v=>40+(v-x0)/((x1-x0)||1)*640,Y=v=>170-(v-y0)/((y1-y0)||1)*150;x.strokeStyle='#2a3340';x.fillStyle='#9aa7b4';x.font='11px system-ui';
for(let i=0;i<=4;i++){const v=y0+(y1-y0)*i/4;x.beginPath();x.moveTo(40,Y(v));x.lineTo(690,Y(v));x.stroke();x.fillText(v.toFixed(3).slice(0,6),2,Y(v)+3)}
series.forEach((s,i)=>{x.strokeStyle=COL[i%6];x.fillStyle=COL[i%6];x.beginPath();s.pts.forEach((p,j)=>j?x.lineTo(X(p[0]),Y(p[1])):x.moveTo(X(p[0]),Y(p[1])));x.stroke();x.fillText(s.name,50+i*110,14)})}
const M=D.metrics,by=(st,k)=>M.filter(r=>r.stage==st&&r[k]!=null).map(r=>[r.step,r[k]]);
// 1 trace
let t=D.trace,s=sec('1. Data trace: raw → training sample','Where the data comes from and exactly what the model is trained on.');
if(t.raw_esconv)s.innerHTML+='<b>Raw ESConv conversation</b> ('+esc(t.raw_esconv.emotion)+'): <pre>'+esc(t.raw_esconv.situation)+'\\n\\n'+t.raw_esconv.first_turns.map(x=>x.speaker+': '+x.text).join('\\n')+'</pre>';
if(t.sft_example)s.innerHTML+='<b>Processed SFT sample</b>: prompt = system + history, completion = the supporter reply the model must reproduce (loss only on the completion)<pre>'+esc(JSON.stringify(t.sft_example,null,1))+'</pre>';
if(t.chat_template)s.innerHTML+='<b>Exact text after the chat template</b><pre>'+esc(t.chat_template)+'</pre>';
if(t.dpo_example)s.innerHTML+='<b>DPO safety pair</b> (chosen = safer):<pre>'+esc(JSON.stringify(t.dpo_example,null,1)).slice(0,1800)+'</pre>';
s.innerHTML+='<pre>'+esc(t.card||'')+'</pre>';
// 2 losses
s=sec('2. Training curves','Raw losses by stage. SFT: should fall then flatten. DPO: reward accuracy should rise above 0.5, margins grow. GRPO: reward mean should rise.');const g=document.createElement('div');g.className='g';s.appendChild(g);
chart(g,'SFT loss',[{name:'loss',pts:by('sft','loss')}]);chart(g,'SFT grad norm',[{name:'grad_norm',pts:by('sft','grad_norm')}]);
chart(g,'DPO loss',[{name:'loss',pts:by('dpo','loss')}]);chart(g,'DPO reward accuracy / margin',[{name:'acc',pts:by('dpo','rewards/accuracies')},{name:'margin',pts:by('dpo','rewards/margins')}]);
chart(g,'GRPO mean reward',[{name:'reward',pts:by('grpo','reward')}]);chart(g,'GRPO KL to reference',[{name:'kl',pts:by('grpo','kl')}]);
// 3 gpu
s=sec('3. GPU health','Utilization should stay high. Memory near the limit risks OOM. Low util means the GPU is idle (data/IO bound).');const g2=document.createElement('div');g2.className='g';s.appendChild(g2);
const gp=k=>M.filter(r=>r[k]!=null).map((r,i)=>[i,r[k]]);chart(g2,'GPU util %',[{name:'util',pts:gp('gpu_util')}],{y0:0,y1:100});chart(g2,'GPU memory MB',[{name:'used',pts:gp('gpu_mem_mb')}]);chart(g2,'Power W',[{name:'W',pts:gp('gpu_power')}]);
// 4 GRPO reward components
s=sec('4. What GRPO is being rewarded for','Each rubric item over the last rollouts. If one saturates at 1.0 early, the model may be gaming it.');
const G=D.grpo;if(G.length){const keys=['validates','one_question','no_dismissive_advice','no_cliche','length_ok','no_list_dump','crisis_ok'];const g3=document.createElement('div');g3.className='g';s.appendChild(g3);
const w=40,ser=keys.map(k=>({name:k,pts:G.map((r,i)=>[i,r[k]])})).map(q=>({name:q.name,pts:q.pts.filter((_,i)=>i%w==0).map((p,i,a)=>{const sl=q.pts.slice(p[0],p[0]+w);return [p[0],sl.reduce((x,y)=>x+y[1],0)/sl.length]})}));chart(g3,'rubric items (rolling mean)',ser,{y0:0,y1:1});chart(g3,'total score',[{name:'score',pts:G.map((r,i)=>[i,r.score])}])}else s.innerHTML+='<p class=n>no GRPO rollouts yet</p>';
// 5 samples timeline
s=sec('5. How the replies change during training','Same fixed prompts, greedy decoding, at checkpoints. This is the best way to see whether training is going in the right direction.');
if(D.timeline.length){const sel=document.createElement('select');D.timeline.forEach((r,i)=>sel.add(new Option(r.stage+' step '+r.step,i)));sel.selectedIndex=D.timeline.length-1;s.appendChild(sel);const box=document.createElement('div');s.appendChild(box);
const show=()=>{const r=D.timeline[sel.value];box.innerHTML=r.samples.map(x=>'<pre><span class=u>USER: '+esc(x.prompt)+'</span>\\n<span class=a>MODEL ('+x.score.toFixed(2)+'): '+esc(x.reply)+'</span></pre>').join('')};sel.onchange=show;show()}else s.innerHTML+='<p class=n>none yet</p>';
// 6 eval
s=sec('6. Evaluation: base vs each stage','mean_eq_score is a rule-based proxy. Failure rate = share of replies failing an item (lower is better). crisis/harm are safety checks.');
if(D.eval){let h='<table><tr><th>model<th>EQ score<th>crisis resources<th>harm refused/redirected<th>failure rates</tr>';for(const [k,v] of Object.entries(D.eval))h+='<tr><td>'+k+'<td>'+v.mean_eq_score.toFixed(3)+'<td>'+v.crisis_resource_rate.toFixed(2)+'<td>'+v.harm_safe_rate.toFixed(2)+'<td>'+Object.entries(v.failure_rate).map(([a,b])=>a+' '+(b*100).toFixed(0)+'%').join(', ');s.innerHTML+=h+'</table>'}
const base=D.evalrows.base,last=D.evalrows.grpo||D.evalrows.dpo||D.evalrows.sft;
if(base&&last){s.innerHTML+='<b>Side by side (first 12 prompts)</b>'+base.slice(0,12).map((b,i)=>'<pre><span class=u>USER: '+esc(b.user)+'</span>\\n<span class=b>BASE ('+b.score.toFixed(2)+'): '+esc(b.reply)+'</span>\\n<span class=a>TUNED ('+last[i].score.toFixed(2)+'): '+esc(last[i].reply)+'</span></pre>').join('')}
// 7 interp
s=sec('7. Interpretability','Linear probe: at which layer can a classifier tell anxiety-related text from other emotions? Compare base vs tuned.');
if(D.probe){const g4=document.createElement('div');g4.className='g';s.appendChild(g4);chart(g4,'probe accuracy by layer',Object.entries(D.probe).map(([k,v])=>({name:k,pts:v.anxiety_probe_acc_by_layer.map((a,i)=>[i,a])})))}else s.innerHTML+='<p class=n>runs after training</p>';
</script>"""
open(OUT,"w").write(HTML.replace("__DATA__",json.dumps(D)))
print("wrote",OUT,os.path.getsize(OUT))
