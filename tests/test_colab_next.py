import ast
import base64
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CHECKS = {
    "colab_next": """
import torch
import colab_transfer as c
assert '.zip' in c.__file__
p={'labels':torch.tensor([1,3,4,6,8,12]),'boxes':torch.zeros(6,4),'scores':torch.ones(6)}
assert c.mapped(p,False)[2].tolist()==[1,4,10,9,6]
assert c.mapped(p,True)[2].tolist()==[1,4]
x=torch.ones(2,6,32,32)
probs={k:torch.full((2,2,32,32),i) for i,k in enumerate(['optical','gated','sar'])}
for i,k in enumerate(['paired','obscured','no_optical','no_sar']):
 assert c.route(c.condition(x,k),probs,.15).unique().item()==[0,1,2,0][i]
assert c.arena.views(100,100,True)[-1]==(40,40,100,100)
from unittest.mock import patch
from types import SimpleNamespace
from PIL import Image
class Detector(torch.nn.Module):
    transform=SimpleNamespace()
    def forward(self, images):
        assert not torch.is_grad_enabled()
        return [dict(boxes=torch.tensor([[336.,192.,1008.,576.]]),scores=torch.tensor([.9]),labels=torch.tensor([3]))]
with patch.object(torch.Tensor,"cuda",lambda x:x):
    forward=c.infer(Detector())
    image=Image.new("RGB",(1344,768))
    row,=c.arena.frame(image,forward,False)
    assert row[0]==2 and row[2:]==[336.,192.,672.,384.]
    assert len(c.arena.frame(image,forward,True))==4
from pathlib import Path
root=Path('test')
for view in ['full','tiles']:
 (root/view).mkdir(parents=True)
 c.write(root/view/'0.json',{'rows':[[[2,.9,0,0,10,10]]] if view=='tiles' else [[]]})
c.write(root/'frames.json',{'rows':[['a',64,64,[[2,0,0,10,10]]]]})
for _ in range(2):
 assert c.retention(root,root,['vehicles'],float('inf'))['vehicles']['small_gained']==1
bank=root/"visarena-transfer"
out=bank/"runs"
out.mkdir(parents=True)
c.write(bank/"ready.json",{"plan":"transfer","source":"d9a6cbebe93c5434c45fcff9d24ae36b8f0713457cd6e1c545b349f7036c2a93","assets":{}})
c.write(out/"summary.json",{})
with patch.object(torch.cuda,"get_device_name",return_value="NVIDIA L4"):
    c.execute(root,"queue","transfer","current",float("inf"))
    c.execute(root,"queue","transfer","current",float("inf"))
    c.write(bank/"ready.json",{"plan":"transfer","source":"unrelated","assets":{}})
    try:c.execute(root,"queue","transfer","current",float("inf"))
    except ValueError as exc:assert str(exc)=="Wrong CPU output"
    else:raise AssertionError("Unexpected CPU version accepted")
from hl import checkpoint
class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight=torch.nn.Parameter(torch.tensor(1.))
    def forward(self,x,targets=None):
        if targets is not None:
            return {"loss":self.weight.square()}
        return [dict(boxes=torch.tensor([[1.,1.,5.,5.],[6.,6.,9.,9.]]),scores=torch.tensor([.9,.8]),labels=torch.tensor([1,3])) for _ in x]
def samples(*args):
    return torch.zeros(4,3,12,12,dtype=torch.uint8),[{"boxes":[[1,1,1,5,5],[2,6,6,9,9]]}]*4
stage=root/"visarena-foundation"
folder=stage/"runs"/"resnet"
folder.mkdir(parents=True)
c.write(folder.parent/"summary.json",{})
c.write(stage/"ready.json",{"plan":"foundation","source":"287e094dab32b73287006025ee98aad2a38b2a0a68f1889c9d2062a35f4d93e2","assets":{}})
with patch.object(torch.cuda,"get_device_name",return_value="NVIDIA L4"), patch.object(c,"MODELS",{}):
    c.execute(root,"queue","foundation","current",float("inf"))
with patch.object(c,"build",lambda key:Tiny()),patch.object(c.renew,"read",samples),patch.object(checkpoint,"INTERVAL",-1):
    batch=c.renew.batch
    def interrupt(data,ids,device):
        assert device.type=="cpu"
        if (folder/"resume.pt").exists():raise c.Pause()
        return batch(data,ids,device)
    with patch.object(c.renew,"batch",interrupt):
        try:c.adapt("resnet",root,folder,float("inf"),"cpu")
        except c.Pause:pass
        else:raise AssertionError("Timed checkpoint missing")
    state=torch.load(folder/"resume.pt",map_location="cpu",weights_only=True)
    assert state["offset"]==2 and state["optimizer"]["state"] and state["cuda_rng"] is None
    _,files=c.adapt("resnet",root,folder,float("inf"),"cpu")
    assert len(files)==4 and not (folder/"resume.pt").exists()
root=Path("combined")
calls=[]
def worker(root,stage,item,source,end):
    calls.append(item)
    out=root/('visarena-'+item)/'runs'
    out.mkdir(parents=True,exist_ok=True)
    c.write(out/'summary.json',{'frames':'mock'})
c.execute=worker
c.run(root,'prepare','detection','test',1)
c.run(root,'queue','all','test',1)
assert calls==['transfer','foundation','transfer','foundation','fusion']
assert len(c.load(root/'visarena-all/summary.json'))==3
from torchvision.models import detection as d
def factory(**kw):
 kw['weights']=None
 kw['weights_backbone']=None
 kw.pop('trainable_backbone_layers')
 return d.fasterrcnn_mobilenet_v3_large_fpn(min_size=64,max_size=96,**kw)
c.MODELS['test']=(factory,None)
net=c.build('test')
assert all(n.startswith('roi_heads.box_predictor.') for n,p in net.named_parameters() if p.requires_grad)
loss=net([torch.rand(3,64,96)]*2,[{'boxes':torch.tensor([[10.,10.,28.,31.]]),'labels':torch.tensor([3])}]*2)
sum(loss.values()).backward()
assert net.roi_heads.box_predictor.cls_score.weight.grad is not None
""",
    "sensors73_75": """
import sensors7375 as v
assert '.zip' in v.__file__
g='urban'
keys=v.menu(g,{'v15':{g:[]}})
assert keys[0]=='V17' and len(keys)>3
assert all(len(k.split(':')[1].split('+'))==3 for k in keys[1:])
from pathlib import Path
bank=Path('a/b/c/data')
out=Path('runs')
out.mkdir()
v.prior=lambda b:Path('prev')
p=Path('prev/runs')
p.mkdir(parents=True)
v.write(p/'router-v17.json',{'private':True})
bank.mkdir(parents=True)
v.write(bank/'ready.json',{'splits':{'urban':[1,2,3,4]}})
v.base.read=lambda *a:None
v.menu=lambda *a:['V17','all:a+b+c']
def measure(*args):
 ids=args[-1]
 control={'score':.5,'per_class':[.5],'support':[2],'domains':{'x':.5}}
 return {'V17':control,'all:a+b+c':dict(control,score=.6 if ids==[1,3] else .4)}
v.old.measure=measure
v.base.quality=lambda x:x['score']
assert v.trial(bank,out,73,'cpu',float('inf'))[0]['urban']==1
assert v.trial(bank,out,74,'cpu',float('inf'))[0]['urban']['chosen']=='V17'
""",
}


@pytest.mark.parametrize("name", CHECKS)
def test_archives(name, tmp_path):
    sources = set()
    for stage in ["prepare", "queue"]:
        nb = json.loads((ROOT / f"notebooks/{name}_{stage}.ipynb").read_bytes())
        code = "".join(nb["cells"][-1]["source"])
        compile(code, name, "exec")
        args = {
            n.targets[0].id: ast.literal_eval(n.value)
            for n in ast.parse(code).body
            if isinstance(n, ast.Assign)
            and getattr(n.targets[0], "id", "") in ("PAYLOAD", "SOURCE")
        }
        raw = base64.b64decode(args["PAYLOAD"], validate=True)
        assert hashlib.sha256(raw).hexdigest() == args["SOURCE"]
        sources.add(args["SOURCE"])
    assert len(sources) == 1
    archive = tmp_path / "worker.zip"
    archive.write_bytes(raw)
    subprocess.run(
        [sys.executable, "-c", CHECKS[name]],
        cwd=tmp_path,
        env=dict(
            os.environ,
            PYTHONPATH=str(archive) + os.pathsep + str(ROOT / "artifacts/ow2/lib"),
        ),
        check=True,
        timeout=180,
    )
