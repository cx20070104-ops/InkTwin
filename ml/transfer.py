"""Learn support-conditioned deformations on paired open handwriting fonts."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from paired import FACES, PATH
from train import FlowNet, sample, grid, root

WORK = root.parent

def project(x):
    # 12x12 local coverage. Center and scale for stable regression.
    return (F.avg_pool2d(x,4).flatten(1)-.12)*3.

def style_inputs(source, target, f):
    return torch.cat((project(source), project(target)-project(source), f.flatten(1)*.45),1)

class Transfer(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(360,96),nn.Tanh(),nn.Linear(96,48),nn.Tanh())
        self.decode = nn.Sequential(nn.Linear(192,128),nn.Tanh(),nn.Linear(128,96),nn.Tanh(),
                                    nn.Linear(96,72),nn.Tanh())

    def forward(self, refs, query):
        n,k,_=refs.shape
        style=self.encode(refs).mean(1)
        m=len(query)//n
        z=torch.cat((project(query),style.repeat_interleave(m,dim=0)),1)
        return self.decode(z).reshape(-1,2,6,6)*4

def perturb(y, n, r):
    # All references and queries in an episode share a writer transformation.
    dev=y.device
    a=torch.rand(n,6,1,1,device=dev)*2-1
    x,v=grid(6,dev).split(1,dim=1)
    b=torch.cat((a[:,0:1]*2.8*x+a[:,1:2]*4*v,a[:,2:3]*2.6*x+a[:,3:4]*2.8*v),1)
    mask=(torch.rand(n,1,1,1,device=dev)<.6).float()
    f=(b*mask).repeat_interleave(r,dim=0)
    y=sample(y,f)
    amount=(a[:,4:5]*mask).repeat_interleave(r,dim=0)
    return y+(F.max_pool2d(y,3,1,1)-y)*amount.relu()*.36 +(-F.max_pool2d(-y,3,1,1)-y)*(-amount).relu()*.2

@torch.no_grad()
def episode(data, teacher, n, k, q, valid=False):
    dev=data.device
    nf,nc,_,_,_=data.shape
    # 4 browser base fonts. Faces 10-12 are excluded from training.
    if valid:
        source=torch.arange(n,device=dev)%4
        target=torch.ones_like(source)*10
    else:
        source=torch.randint(4,(n,),device=dev)
        target=torch.randint(10,(n,),device=dev)
    # The support set and the query set cannot overlap.
    start=nc-256 if valid else 0
    count=256 if valid else nc-256
    offset=torch.randint(count,(n,1),device=dev)
    index=start+(offset+torch.arange(k+q,device=dev))%count
    x=data[source[:,None],index].reshape(n*(k+q),1,48,48)
    y=data[target[:,None],index].reshape_as(x)
    if not valid:
        y=perturb(y,n,k+q)
    def split(z):
        a,b=z.reshape(n,k+q,1,48,48).split((k,q),1)
        return a.flatten(0,1),b.flatten(0,1)
    a,x=split(x)
    b,y=split(y)
    f=teacher(torch.cat((a,b),1))
    return style_inputs(a,b,f).reshape(n,k,-1),x,y

def metric(x,y):
    return (F.avg_pool2d(x,4)-F.avg_pool2d(y,4)).abs().flatten(1).mean(1)

def objective(x,y,flow):
    image=sample(x,flow)
    # Centered cosine similarity discourages empty output for a thinner pen.
    def similarity(size):
        a=F.avg_pool2d(image,size).flatten(1)
        b=F.avg_pool2d(y,size).flatten(1)
        return 1-F.cosine_similarity(a-a.mean(1,keepdim=True),b-b.mean(1,keepdim=True)).mean()
    smooth=(flow[:,:,:,1:]-flow[:,:,:,:-1]).square().mean()+(flow[:,:,1:,:]-flow[:,:,:-1,:]).square().mean()
    return similarity(4)+.5*similarity(2)+.35*similarity(6)+.011*smooth+.0025*flow.square().mean()

def train(args):
    dev=args.device
    torch.set_num_threads(4)
    torch.manual_seed(193)
    data=torch.from_numpy(np.stack([np.load(PATH/(name+'.npy')) for name in FACES[:11]])).to(dev).unsqueeze(2).float()/255
    teacher=FlowNet()
    teacher.load_state_dict(torch.load(WORK/'flow.pt',map_location='cpu',weights_only=True))
    teacher=teacher.eval().to(dev)
    model=Transfer().to(dev)
    opt=torch.optim.AdamW(model.parameters(),lr=.001)
    sched=torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=.0018, total_steps=args.steps,pct_start=.06)
    valid=episode(data,teacher,32,24,16,True)
    refs,vx,vy=valid
    base=metric(vx,vy)
    t=time.monotonic()
    print('device',dev,'parameters',sum(p.numel() for p in model.parameters()),'base',base.mean().item(),flush=True)
    best=1.
    for step in range(1,args.steps+1):
        batch,x,y=episode(data,teacher,args.batch,8 if step%3 else 16,8)
        pred=model(batch,x)
        loss=objective(x,y,pred)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),2.)
        opt.step()
        sched.step()
        if step in (1,25,50,100) or step%250==0 or step==args.steps:
            with torch.no_grad():
                test=metric(sample(vx,model(refs,vx)),vy)
                score=test.mean().item()
                print(step,round(time.monotonic()-t,1),round(loss.item(),6),round(score,6),round((test<base).float().mean().item(),4),flush=True)
                if score<best:
                    best=score
                    torch.save(model.state_dict(),WORK/'transfer.pt')
                    (WORK/'transfer-metrics.json').write_text(json.dumps(dict(**vars(args),step=step,baseline=base.mean().item(),adapted=best),indent=2)+'\n')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--device',default='mps' if torch.backends.mps.is_available() else 'cpu')
    parser.add_argument('--batch',type=int,default=12)
    parser.add_argument('--steps',type=int,default=8000)
    train(parser.parse_args())
