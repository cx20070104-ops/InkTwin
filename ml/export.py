"""Export a portable ONNX evaluator. Test its numerical agreement with torch."""
from train import FlowNet,root
import numpy as np, torch, onnxruntime as ort
model=FlowNet()
model.load_state_dict(torch.load(root.parent/'flow.pt',map_location='cpu',weights_only=True))
model.eval()
dest=root.parents[1]/'public'/'flow.onnx'
test=torch.rand(5,2,48,48)
torch.onnx.export(model,test,dest,input_names=['pairs'],output_names=['field'],opset_version=17,
                  dynamic_axes={'pairs':{0:'batch'},'field':{0:'batch'}},dynamo=False)
session=ort.InferenceSession(str(dest),providers=['CPUExecutionProvider'])
for n in (1,3,5):
    ref=model(test[:n]).detach().numpy()
    actual=session.run(None,{'pairs':test[:n].numpy()})[0]
    print(n,abs(ref-actual).max())
    np.testing.assert_allclose(ref,actual,atol=2e-4)
