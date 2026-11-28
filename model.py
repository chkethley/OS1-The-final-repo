"""The original Lint character Transformer architecture."""
import torch
from torch import nn
from torch.nn import functional as F
C,D,H,L=96,320,5,4
class GPT(nn.Module):
 def __init__(self,v):
  super().__init__(); self.emb=nn.Embedding(v,D); self.pos=nn.Embedding(C,D); self.blocks=nn.ModuleList([Block() for _ in range(L)]); self.norm=nn.LayerNorm(D); self.out=nn.Linear(D,v,bias=False); self.apply(self.init); self.out.weight=self.emb.weight
 @staticmethod
 def init(m):
  if isinstance(m,(nn.Linear,nn.Embedding)):
   nn.init.normal_(m.weight,std=.02)
   if isinstance(m,nn.Linear) and m.bias is not None: nn.init.zeros_(m.bias)
 def forward(self,x):
  x=self.emb(x)+self.pos(torch.arange(x.shape[1],device=x.device))
  for b in self.blocks: x=b(x)
  return self.out(self.norm(x))
class Block(nn.Module):
 def __init__(self):
  super().__init__(); self.n1=nn.LayerNorm(D); self.n2=nn.LayerNorm(D); self.qkv=nn.Linear(D,3*D,bias=False); self.proj=nn.Linear(D,D,bias=False); self.ff=nn.Sequential(nn.Linear(D,4*D),nn.GELU(),nn.Linear(4*D,D))
 def forward(self,x):
  b,t,d=x.shape; q,k,v=self.qkv(self.n1(x)).reshape(b,t,3,H,d//H).permute(2,0,3,1,4).unbind(0); z=F.scaled_dot_product_attention(q,k,v,is_causal=True); x=x+self.proj(z.transpose(1,2).reshape(b,t,d)); return x+self.ff(self.n2(x))
