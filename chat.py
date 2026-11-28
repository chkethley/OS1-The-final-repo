"""Lint's small tool-use runtime. No network or external services."""
import argparse,json,torch
from pathlib import Path
from model import GPT,C
from memory import MemoryBank,key,prompt,evidence
P=Path(__file__).resolve().parent
class Lint:
 def __init__(self,checkpoint=P/'lint.pt',database=P/'memory.sqlite'):
  torch.set_num_threads(4)
  ck=torch.load(checkpoint,map_location='cpu',weights_only=True); self.chars=ck['chars']; self.stoi={c:i for i,c in enumerate(self.chars)}; self.brain=GPT(len(self.chars)); self.brain.load_state_dict(ck['model']); self.brain.eval(); self.bank=MemoryBank(database)
 @torch.inference_mode()
 def generate(self,p):
  if any(c not in self.stoi for c in p): raise ValueError('Question contains a character outside the tokenizer')
  seq=torch.tensor([[self.stoi[c] for c in p]]); out=''
  for _ in range(20):
   tok=self.brain(seq[:,-C:])[:,-1,:].argmax(-1,keepdim=True); seq=torch.cat([seq,tok],1); c=self.chars[tok.item()]; out+=c
   if c in '.\n': break
  return out.strip().rstrip('.')
 def ask(self,q):
  decision=self.generate(prompt(q)); k=key(q); value=None; answer=decision
  if decision=='Search' and k:
   value=self.bank.recall(k); answer=self.generate(evidence(q,value))
  return dict(question=q,decision=decision,retrieved=value,answer=answer)
if __name__=='__main__':
 p=argparse.ArgumentParser(); p.add_argument('--database',default=str(P/'memory.sqlite')); sub=p.add_subparsers(dest='command',required=True)
 a=sub.add_parser('ask'); a.add_argument('question'); r=sub.add_parser('remember'); r.add_argument('name'); r.add_argument('value'); h=sub.add_parser('history'); h.add_argument('name'); a=p.parse_args()
 if a.command=='ask': print(json.dumps(Lint(database=a.database).ask(a.question),indent=2))
 else:
  b=MemoryBank(a.database)
  if a.command=='remember': b.remember(a.name,a.value); print('Stored.')
  else: print(json.dumps(b.history(a.name),indent=2))
