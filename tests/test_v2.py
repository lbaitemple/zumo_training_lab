import unittest,tempfile
from pathlib import Path
import numpy as np
import torch
from ppo import Actor,gae
from gpu_ppo import GPU_PPO
from environment import Sumo,rule
from sim_pool import SimPool
from curriculum import stage_at,pick
from evaluate_parallel import evaluate_parallel
from export import export

class TestV2(unittest.TestCase):
    def test_preserve_old_actor(self):
        r=np.random.default_rng(41)
        a=Actor(r);b=a.widen((10,32,32,2),r)
        x=r.uniform(-1,1,(128,10)).astype(np.float32)
        np.testing.assert_allclose(a.act(x[:,:6]),b.act(x),atol=1e-6)
        np.testing.assert_equal(a.logstd,b.logstd)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"test.npz";b.save(p)
            np.testing.assert_allclose(Actor.load(p).act(x),b.act(x))
        with self.assertRaises(ValueError):b.widen((6,16,16,2),r)
    def test_obs_and_seed(self):
        a=Sumo(17,True,False);b=Sumo(17,True,True)
        for _ in range(5):
            action=np.array([[.8,.6],[-.2,.5]])
            x,_,_,_=a.step(action);y,_,_,_=b.step(action)
            np.testing.assert_allclose(x,y[:,:6])
            np.testing.assert_allclose(y[:,8:],action,atol=1e-6)
        self.assertEqual(b.global_observation(0,y).shape,(24,))
        np.testing.assert_allclose(rule(x[0]),rule(y[0]))
    def test_torch_bridge_update(self):
        torch.set_num_threads(1)
        for device in ["cpu"]+(["cuda"] if torch.cuda.is_available() else [])+(["mps"] if torch.backends.mps.is_available() else []):
            r=np.random.default_rng(4);a=Actor(r).widen((10,32,32,2),r)
            ag=GPU_PPO(a,device,4)
            x=r.normal(size=(32,10)).astype(np.float32);g=r.normal(size=(32,24)).astype(np.float32)
            with torch.no_grad():actual=torch.tanh(ag.actor(ag.tensor(x))).cpu().numpy()
            np.testing.assert_allclose(actual,a.act(x),atol=1e-5)
            _,z,lp,_=ag.rollout(x,g)
            before=ag.actor.numpy_actor().net.p["W2"].copy()
            stats=ag.update((x,g,z,lp,r.normal(size=32),r.normal(size=32)),epochs=2,minibatch=16)
            self.assertTrue(np.isfinite(stats).all())
            self.assertFalse(np.array_equal(before,ag.actor.numpy_actor().net.p["W2"]))
    def test_spawn(self):
        with SimPool(2,2,13,False,extended=True) as s:
            x,g=s.reset([1,2]);self.assertEqual(x.shape,(2,2,10));self.assertEqual(g.shape,(2,2,24))
            x,g,r,d,w,c=s.step(np.zeros((2,2,2)))
            self.assertEqual(r.shape,(2,2));self.assertTrue(np.isfinite(g).all())
    def test_curriculum(self):
        self.assertEqual(stage_at("auto",0,[2,3,4,5]),"approach")
        self.assertEqual(stage_at("auto",2,[2,3,4,5]),"pursuit")
        self.assertEqual(stage_at("auto",14,[2,3,4,5]),"selfplay")
        self.assertEqual(pick("target",np.random.default_rng(0),[Actor()],target="random",mix=1)[0],"random")
    def test_eval_and_legacy(self):
        a=Actor.load(Path(__file__).resolve().parents[1]/"policies/seed.npz")
        b=a.widen((10,32,32,2),np.random.default_rng(7))
        old,old_matches=evaluate_parallel(a,"random",4,88888,2,2)
        new,new_matches=evaluate_parallel(b,"random",4,88888,2,2)
        for r,m in ((old,old_matches),(new,new_matches)):
            self.assertEqual(sum(r[k] for k in ("wins","losses","draws")),4)
            self.assertEqual(sorted(x["seed"] for x in m),list(range(88888,88892)))
    def test_export(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);a=Actor(dims=(10,32,32,2));a.save(p/"test.npz");export(p/"test.npz",p/"actor.h")
            self.assertIn("INPUTS=10",(p/"actor.h").read_text())
if __name__=="__main__":unittest.main()
