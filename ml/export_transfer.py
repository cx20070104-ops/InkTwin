"""Pack two MLPs as little-endian floats for the synchronous browser glyph renderer."""
from transfer import WORK,Transfer,style_inputs
import numpy as np
import torch
import json

net=Transfer()
net.load_state_dict(torch.load(WORK/'transfer.pt',map_location='cpu',weights_only=True))
net.eval()
out=WORK.parent/'public'/'transfer-v1.bin'
flat=np.concatenate([p.detach().numpy().reshape(-1) for p in net.parameters()])
assert len(flat)==83384
flat.astype('<f4').tofile(out)
print(out,len(flat))

# The browser reproduces these synthetic inputs without using an external RNG.
def vector(n, factor, shift):
    return ((torch.arange(n)*factor+shift)%251).float()/250.

with torch.no_grad():
    a,b,c=[vector(2304,w,j).reshape(1,1,48,48) for w,j in [(13,3),(7,5),(19,1)]]
    f=vector(72,11,2).reshape(1,2,6,6)*2.-1.
    refs=style_inputs(a,b,f).unsqueeze(0)
    expected=net(refs,c).flatten().tolist()
    path=WORK.parent/'tests'/'transfer-reference.json'
    path.write_text(json.dumps(expected,indent=2)+'\n')
