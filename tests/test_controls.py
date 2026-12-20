import json,unittest
import numpy as np
from reward_config import DEFAULT_REWARD,resolve_reward,select_reward
from environment import Sumo,HORIZON,MATCH_SECONDS,DT
from scripts.checkpoint_source import validate_metadata

class TestControls(unittest.TestCase):
    def test_reward_defaults_inherit_and_override(self):
        self.assertEqual(resolve_reward(),DEFAULT_REWARD)
        self.assertEqual(select_reward("inherit",'{"push":30}',{"draw_penalty":8})["draw_penalty"],8)
        self.assertEqual(select_reward("default","{}",{"draw_penalty":8})["draw_penalty"],5)
        self.assertEqual(select_reward("finishing")["stall_penalty"],.03)
        for invalid in ('{"push":NaN}','{"push":true}','{"push":"30"}','{"push":-1}',
                        '{"wrong":1}','{"push":3,"push":4}','[1,2]'):
            with self.assertRaises(ValueError):resolve_reward(invalid)

    def test_push_and_stall_reward(self):
        old=np.array([[0.,0.,0.],[.15,0.,np.pi]])
        new=old.copy();new[1,0]+=.02
        a=np.array([[.8,.8],[0.,0.]])
        base=Sumo.shaping_v2(old,new,a,True)
        more=Sumo.shaping_v2(old,new,a,True,{"push":25})
        self.assertAlmostEqual(float(more[0]-base[0]),.20,places=6)
        stall=Sumo.shaping_v2(old,old,a,True,{"stall_penalty":.03})
        self.assertAlmostEqual(float(stall[0]-Sumo.shaping_v2(old,old,a,True)[0]),-.03,places=6)

    def test_draw_penalty_changes_reward_not_result(self):
        x=Sumo(12,False,True);y=Sumo(12,False,True,reward_weights={"draw_penalty":11})
        x.t=y.t=HORIZON-1
        _,r0,d0,i0=x.step(np.zeros((2,2)))
        _,r1,d1,i1=y.step(np.zeros((2,2)))
        self.assertTrue(d0 and d1 and i0["draw"] and i1["draw"])
        np.testing.assert_allclose(r1-r0,[-6,-6],atol=1e-6)

    def test_full_150_second_idle_match(self):
        self.assertEqual(MATCH_SECONDS,150)
        self.assertEqual(HORIZON,1500)
        self.assertAlmostEqual(DT*HORIZON,150)
        env=Sumo(12,False,True)
        for step in range(HORIZON):
            _,r,done,info=env.step(np.zeros((2,2)))
            self.assertEqual(done,step==HORIZON-1)
        self.assertTrue(info["draw"])
        self.assertIsNone(info["winner"])
        self.assertAlmostEqual(float(r[0]),-DEFAULT_REWARD["time_penalty"]-DEFAULT_REWARD["draw_penalty"],places=5)

    def test_run_source(self):
        repo="owner/zumo_mujoco"
        data={"status":"completed","conclusion":"failure","repository":{"full_name":repo},
              "head_repository":{"full_name":repo},"event":"workflow_dispatch","head_branch":"main",
              "path":".github/workflows/train-cpu.yml"}
        validate_metadata(data,repo,"main","zumo-cpu-experiment")
        for k,v in (("event","pull_request"),("head_branch","untrusted"),("status","in_progress"),
                    ("path",".github/workflows/ci.yml"),("head_repository",{"full_name":"fork/zumo"})):
            with self.assertRaises(ValueError):
                validate_metadata({**data,k:v},repo,"main","zumo-cpu-experiment")

if __name__=="__main__":unittest.main()
