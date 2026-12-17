import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from dataset import splits,DIM,solve
from model import Cortex,Hub,integrate,route,group
from run_experiments import simulate
class TestV2(unittest.TestCase):
    def test_split_and_oracle(self):
        d=splits(3,60,20,80); sets=[{tuple(r['atoms']) for r in rows} for rows in d.values()]
        for i,s in enumerate(sets):
            for t in sets[i+1:]: self.assertFalse(s&t)
        for rows in d.values():
            for r in rows:
                self.assertEqual(solve(r['atoms'],r['query']),(r['truth'],r['kind']))
                if r['truth']>=0:self.assertEqual(r['choices'][r['correct_index']],r['truth'])
    def test_gradients_and_prior(self):
        model=Cortex(DIM,layers=8); x=torch.rand(12,DIM); y=torch.arange(12)%2
        logits,e,obj=model(x)
        (torch.nn.functional.cross_entropy(logits,y)+.025*obj).backward()
        for name,p in model.named_parameters():
            self.assertIsNotNone(p.grad,name);self.assertTrue(torch.isfinite(p.grad).all(),name);self.assertGreater(p.grad.abs().sum().item(),0,name)
        self.assertEqual(e.shape,(12,6,8))
    def test_local_gradient_exact(self):
        m=Cortex(DIM,layers=4); x=torch.rand(3,DIM); h,s=m.start(x)
        states=[v.detach().requires_grad_() for v in s]; p=torch.rand(3,4)+.2
        lower=[h]+states[:-1]; r=[a-g(b) for a,g,b in zip(lower,m.gen,states)]
        f=sum(.5*(v.square()*p[:,j:j+1]).sum() for j,v in enumerate(r))+.5*(states[-1]-m.prior).square().sum()
        exact=torch.autograd.grad(f,states)
        new,_,_,_=m.step(h,states,p,eta=.22)
        for a,b,g in zip(states,new,exact): torch.testing.assert_close((a-b)/.22,g,atol=1e-5,rtol=1e-5)
    def test_brake_and_routes(self):
        c=torch.zeros(1,4); drive=torch.tensor([[3.,0.,0.,0.]])
        for _ in range(6):c=integrate(c,drive)
        self.assertGreater(float(c.max()),1); self.assertEqual(float(c[0,1]),0)
        l=route(c,'local',8); self.assertGreater(float(l[0,0]),0);self.assertEqual(float(l[0,7]),0)
        self.assertTrue(torch.all(route(c,'pooled',8)>0));self.assertTrue(torch.all(route(c,'off',8)==0))
        self.assertEqual(group(torch.ones(2,6,8),4).shape,(2,6,4))
    def test_gate_can_halt(self):
        m=Cortex(DIM,layers=8); h=Hub(4);x=torch.rand(4,DIM)
        _,_,a,k=simulate(m,x,h,torch.zeros(4),torch.ones(4),torch.full((4,),-10.),'local',critical=.01)
        self.assertTrue(a.all()); self.assertTrue(torch.all(k<6))
        _,_,a,k=simulate(m,x,h,torch.zeros(4),torch.ones(4),torch.full((4,),-10.),'off',critical=.01)
        self.assertFalse(a.any())
if __name__=='__main__':unittest.main()
