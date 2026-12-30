"""Pretrain an inverse warp estimator from synthetic pairs of open glyphs."""
from pathlib import Path
from fonts import root
import json, time, argparse
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

# A compact encoder for fast, offline personalization. Inputs are ink coverage
# (white=0, ink=1). Output is a 6x6 sampling displacement in 48px coordinates.
class FlowNet(nn.Module):
    def __init__(self):
        super().__init__()
        layers=[]
        prev=2
        for n,stride in [(24,1),(32,2),(32,1),(48,2),(48,1),(64,2),(64,1),(64,1)]:
            layers.extend([nn.Conv2d(prev,n,3,stride,1,bias=False),nn.BatchNorm2d(n),nn.SiLU()])
            prev=n
        self.layers=nn.Sequential(*layers)
        self.output=nn.Conv2d(64,2,3,padding=1)
    def forward(self, pair):
        return self.output(self.layers(pair))*3.

def dataset(names,dev):
    return torch.as_tensor(np.concatenate([np.load(root/(n+'.npy')) for n in names.split()]),device=dev).unsqueeze(1).float()/255.

def grid(size,dev):
    a=torch.linspace(-1,1,size,device=dev)
    y,x=torch.meshgrid(a,a,indexing='ij')
    return torch.stack((x,y),0).unsqueeze(0)
def sample(source,flow):
    xy=grid(48,source.device)+F.interpolate(flow,size=(48,48),mode='bilinear',align_corners=True)/23.5
    return F.grid_sample(source,xy.permute(0,2,3,1),align_corners=True)

def batch(data,n):
    dev=data.device
    glyph=data[torch.randint(len(data),(n,),device=dev)]
    def noise(*dims): return torch.rand(n,*dims,device=dev)*2.-1.
    x,y=grid(6,dev).split(1,dim=1)
    # Constant baseline offsets, shear, aspect and smoothly varying curvature.
    dx=x*noise(1,1,1)*3.5 + y*noise(1,1,1)*5.5
    dy=x*noise(1,1,1)*4.0 + y*noise(1,1,1)*3.5
    local=F.interpolate(noise(2,3,3),size=(6,6),mode='bilinear',align_corners=True)
    flow=torch.cat((dx,dy),1)+local*2.1+noise(2,1,1)*.8
    # Simulate threshold, blur and pen-width variation independently of flow.
    ink=noise(1,1,1)
    dilate=F.max_pool2d(glyph,3,1,1)
    erode=-F.max_pool2d(-glyph,3,1,1)
    target=glyph+ink.relu()*(dilate-glyph)*.72+(-ink).relu()*(erode-glyph)*.38
    dest=sample(target,flow)
    dest=(dest*(1+noise(1,1,1)*.25)+noise(1,48,48)*.05).clamp(0,1)
    return torch.cat((glyph,dest),1),flow

@torch.no_grad()
def validate(model,test):
    model.eval()
    inp,flow=test
    pred=model(inp)
    glyph,target=inp.split(1,dim=1)
    def mae(t): return (t-target).abs().mean().item()
    result=dict(samples=len(inp),zero_flow_mae=mae(glyph),estimated_flow_mae=mae(sample(glyph,pred)),
                oracle_flow_mae=mae(sample(glyph,flow)),field_mae_px=(flow-pred).abs().mean().item())
    model.train()
    return result

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--steps',type=int,default=9000)
    parser.add_argument('--batch',type=int,default=96)
    parser.add_argument('--device',default='mps' if torch.backends.mps.is_available() else 'cpu')
    args=parser.parse_args()
    dev=args.device
    torch.manual_seed(167)
    torch.set_num_threads(4)
    train=dataset('wen marker yo xiao j1 j2 j3 j4 j5 j6 j8',dev)
    test=batch(dataset('j7 j9',dev),384)
    model=FlowNet().to(dev)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.002)
    schedule=torch.optim.lr_scheduler.OneCycleLR(optimizer,max_lr=.0025,total_steps=args.steps,pct_start=.07)
    print('device',dev,'parameters',sum(p.numel() for p in model.parameters()),flush=True)
    t=time.time()
    best=1e10
    for step in range(1,args.steps+1):
        inp,flow=batch(train,args.batch)
        pred=model(inp)
        loss=F.smooth_l1_loss(pred,flow,beta=.8)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
        if step in (1,50,100) or step%500==0 or step==args.steps:
            scores=validate(model,test)
            print(step,round(time.time()-t,2),loss.item(),scores,flush=True)
            if scores['estimated_flow_mae']<best:
                best=scores['estimated_flow_mae']
                torch.save(model.state_dict(),root.parent/'flow.pt')
                (root.parent/'metrics.json').write_text(json.dumps(dict(step=step,**vars(args),**scores),indent=2))
if __name__=='__main__':main()
