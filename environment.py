"""Actual MuJoCo rigid-body contacts, planar differential-track force model."""
from pathlib import Path
import math
import numpy as np
import mujoco
from reward_config import resolve_reward

MODEL=Path(__file__).resolve().parent/"models"/"sumo.xml"
RADIUS=.50
EDGE=.445
DT=.1
MATCH_SECONDS=150
HORIZON=round(MATCH_SECONDS/DT)
HALF_TRACK=.0425
MAX_SPEED=.30
# Robot frame x forward, y left.
FLOOR=np.array([[.050,.035],[.053,0.],[.050,-.035]])
IR=((.041,.036,math.radians(65)),(.053,0.,0.),(.041,-.036,math.radians(-65)))
GROUP=np.array([0,1,0,0,0,0],dtype=np.uint8)
OFFSETS=np.deg2rad([-20.,0.,20.])

class Sumo:
    def __init__(self,seed=0,randomize=True,extended=False,reward_version="v2",reward_weights=None):
        self.extended=extended
        self.reward_version=reward_version
        self.reward_weights=resolve_reward(reward_weights)
        self.model=mujoco.MjModel.from_xml_path(str(MODEL))
        self.data=mujoco.MjData(self.model)
        self.rng=np.random.default_rng(seed)
        self.randomize=randomize
        self.ids=[mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_BODY,n) for n in ("A","B")]
        self.geom_owners={i:int(self.model.geom_bodyid[i]) for i in range(self.model.ngeom)}
        self.qidx=np.array([[self.model.jnt_qposadr[mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_JOINT,k+"_"+j)] for j in ("x","y","yaw")] for k in ("A","B")])
        self.vidx=np.array([[self.model.jnt_dofadr[mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_JOINT,k+"_"+j)] for j in ("x","y","yaw")] for k in ("A","B")])
        self.base=np.array([self.model.body_pos[b,:2] for b in self.ids])
        self.nstep=round(DT/self.model.opt.timestep)
        self.gains=np.ones((2,2))
        self.traction=np.ones(2)
        self.latency=np.zeros(2,dtype=int)
        self.prev_actions=np.zeros((2,2))
        self.last_applied=np.zeros((2,2))
        self.t=0; self.ended=False
        self.reset()

    def reset(self,easy=False):
        mujoco.mj_resetData(self.model,self.data)
        direction=self.rng.uniform(-np.pi,np.pi)
        vec=np.array([np.cos(direction),np.sin(direction)])
        pos=np.array([vec*self.rng.uniform(.14,.22),-vec*self.rng.uniform(.14,.22)])
        spread=.18 if easy else 1.2
        yaw=np.array([direction+np.pi,direction])+self.rng.uniform(-spread,spread,2)
        self.data.qpos[self.qidx[:,:2]]=pos-self.base
        self.data.qpos[self.qidx[:,2]]=yaw
        self.prev_actions[:]=0.; self.last_applied[:]=0.
        self.t=0; self.ended=False
        self.gains=self.rng.uniform(.85,1.15,(2,2)) if self.randomize else np.ones((2,2))
        self.traction=self.rng.uniform(.8,1.2,2) if self.randomize else np.ones(2)
        self.latency=(self.rng.random(2)<.12).astype(int) if self.randomize else np.zeros(2,dtype=int)
        mujoco.mj_forward(self.model,self.data)
        return self.observations()

    def poses(self):
        return np.column_stack((self.data.qpos[self.qidx[:,:2]]+self.base,self.data.qpos[self.qidx[:,2]]))

    def raw_floor(self,poses):
        allfloor=[]
        for x,y,a in poses:
            c,s=math.cos(a),math.sin(a)
            xy=FLOOR@np.array([[c,s],[-s,c]])+np.array([x,y])
            rad=np.linalg.norm(xy,axis=1)
            # Soft reflectance transition around white boundary, 1=white.
            allfloor.append(np.clip((rad-EDGE+.003)/.006,0,1))
        return np.array(allfloor)

    def observations(self):
        poses=self.poses()
        obs=np.zeros((2,6))
        obs[:,:3]=self.raw_floor(poses)
        gid=np.zeros(1,dtype=np.int32)
        for i,(x,y,a) in enumerate(poses):
            c,s=math.cos(a),math.sin(a)
            for j,(dx,dy,ang) in enumerate(IR):
                origin=np.array([x+dx*c-dy*s,y+dx*s+dy*c,.025])
                strength=0.
                for off in OFFSETS:
                    angle=a+ang+off
                    vec=np.array([math.cos(angle),math.sin(angle),0.])
                    distance=mujoco.mj_ray(self.model,self.data,origin,vec,GROUP,False,self.ids[i],gid)
                    if distance>=0 and int(gid[0])>=0 and self.geom_owners[int(gid[0])]==self.ids[1-i]:
                        strength=max(strength,max(0.,1.-distance/.30))
                obs[i,3+j]=strength
        if self.randomize:
            # Independently noisy normalized sensor model; not an optical calibration.
            obs=np.clip(obs+self.rng.normal(0.,.015,obs.shape),0.,1.)
        if self.extended:
            v=self.data.qvel[self.vidx]; yaw=poses[:,2]
            fwd=v[:,0]*np.cos(yaw)+v[:,1]*np.sin(yaw)
            speeds=np.column_stack((fwd-HALF_TRACK*v[:,2],fwd+HALF_TRACK*v[:,2]))
            obs=np.concatenate((obs,np.clip(speeds/MAX_SPEED,-1,1),self.prev_actions),axis=1)
        return obs.astype(np.float32)

    def global_observation(self,i,obs):
        p=self.poses(); v=self.data.qvel[self.vidx]
        vals=[]
        for j in (i,1-i):
            x,y,a=p[j]
            vals.extend([x/RADIUS,y/RADIUS,math.cos(a),math.sin(a),
                         v[j,0]/MAX_SPEED,v[j,1]/MAX_SPEED,v[j,2]/6.])
        return np.concatenate((np.clip(vals,-5,5),obs[i])).astype(np.float32)

    @staticmethod
    def shield(action,floor):
        action=np.clip(np.asarray(action,dtype=float),-1,1)
        if np.max(floor)>.65 and np.mean(action)>0.:
            return np.array([-.45,-.45])
        return action

    def contact(self):
        for c in self.data.contact:
            own1=self.geom_owners[int(c.geom1)]
            own2=self.geom_owners[int(c.geom2)]
            if {own1,own2}==set(self.ids):return True
        return False

    def apply_forces(self,actions):
        p=self.poses();v=self.data.qvel[self.vidx]
        for i,body in enumerate(self.ids):
            a=p[i,2]; c,s=math.cos(a),math.sin(a)
            fwd=v[i,0]*c+v[i,1]*s
            side=-v[i,0]*s+v[i,1]*c; w=v[i,2]
            track_v=np.array([fwd-HALF_TRACK*w,fwd+HALF_TRACK*w])
            target=MAX_SPEED*actions[i]*self.gains[i]
            # Velocity-dependent motor traction and lateral scrub; ground
            # locomotion approximation (contacts between chassis use MuJoCo).
            tr=self.traction[i]
            forces=np.clip(3.2*(target-track_v),-1.1*tr,1.1*tr)
            thrust=float(np.sum(forces))
            sideways=float(np.clip(-4.0*side,-1.6*tr,1.6*tr))
            torque=HALF_TRACK*(forces[1]-forces[0])
            self.data.xfrc_applied[body]=[thrust*c-sideways*s,thrust*s+sideways*c,0,0,0,torque]

    def step(self,actions):
        if self.ended:raise RuntimeError("reset after terminal match")
        actions=np.asarray(actions,dtype=float)
        if actions.shape!=(2,2) or not np.all(np.isfinite(actions)):raise ValueError("expected finite action (2,2)")
        old=self.poses()
        raw=self.raw_floor(old)
        # Optional one-control-tick delay; shield evaluates current true local
        # floor signal after the delay in this sim, before actuator application.
        delayed=np.where(self.latency[:,None]>0,self.prev_actions,actions)
        self.prev_actions=np.clip(actions,-1,1)
        applied=np.array([self.shield(delayed[i],raw[i]) for i in range(2)])
        self.last_applied=applied.copy()
        contact=False; winner=None; exits=np.zeros(2,dtype=bool)
        for _ in range(self.nstep):
            self.apply_forces(applied)
            mujoco.mj_step(self.model,self.data)
            contact=contact or self.contact()
            exits=np.linalg.norm(self.poses()[:,:2],axis=1)>=RADIUS
            if np.any(exits):break
        mujoco.mj_forward(self.model,self.data)
        new=self.poses(); self.t+=1
        self.ended=bool(np.any(exits) or self.t>=HORIZON)
        if np.any(exits):
            if exits[0]!=exits[1]: winner=1 if exits[0] else 0
            if self.reward_version=="v2":
                w=self.reward_weights
                rewards=np.array([w["win_bonus"],-w["loss_penalty"]] if winner==0 else
                                 [-w["loss_penalty"],w["win_bonus"]] if winner==1 else
                                 [-w["draw_penalty"],-w["draw_penalty"]])
            else:
                rewards=np.array([15.,-15.] if winner==0 else [-15.,15.] if winner==1 else [-3.,-3.])
        else:
            if self.reward_version=="v2":
                rewards=self.shaping_v2(old,new,applied,contact,self.reward_weights)
                if self.ended:rewards-=self.reward_weights["draw_penalty"]
            else:
                rewards=self.shaping(old,new,applied,contact)
                if self.ended:rewards-=3.
        return self.observations(),rewards.astype(np.float32),self.ended,{"winner":winner,"contact":contact,"draw":self.ended and winner is None,"applied":applied.copy()}

    @staticmethod
    def shaping_v2(old,new,actions,contact,reward_weights=None):
        w=resolve_reward(reward_weights)
        # Signed progress avoids repeated out-and-back reward harvesting.
        r0=np.linalg.norm(old[:,:2],axis=1)
        r1=np.linalg.norm(new[:,:2],axis=1)
        d0=np.linalg.norm(old[1,:2]-old[0,:2])
        d1=np.linalg.norm(new[1,:2]-new[0,:2])
        rewards=np.full(2,-w["time_penalty"])
        for i in range(2):
            j=1-i
            def facing(p):
                dx,dy=p[j,:2]-p[i,:2]
                return math.cos(math.atan2(dy,dx)-p[i,2])
            rewards[i]+=w["heading"]*(facing(new)-facing(old))
            rewards[i]+=w["approach"]*(d0-d1)*max(.15,(facing(old)+1)*.5)
            # Credit sustained forward contact and signed outward displacement.
            if contact and actions[i].mean()>.15 and facing(old)>.3:
                progress=r1[j]-r0[j]
                rewards[i]+=w["push"]*progress+w["contact_bonus"]
                # Penalize forward contact with negligible outward opponent progress.
                if progress<.001:rewards[i]-=w["stall_penalty"]
            # Signed boundary potential also rewards retreat.
            rewards[i]-=w["boundary_progress"]*(max(0,r1[i]-.30)-max(0,r0[i]-.30))
            rewards[i]-=w["edge_penalty"]*float(r1[i]>.40)
            rewards[i]-=w["turn_penalty"]*abs(actions[i,0]-actions[i,1])
        return np.clip(rewards,-1.,1.)

    @staticmethod
    def shaping(old,new,actions,contact):
        radii0=np.linalg.norm(old[:,:2],axis=1);radii1=np.linalg.norm(new[:,:2],axis=1)
        dist0=np.linalg.norm(old[1,:2]-old[0,:2]);dist1=np.linalg.norm(new[1,:2]-new[0,:2])
        r=np.full(2,-.015)
        for i in range(2):
            j=1-i
            def align(p):
                dx,dy=p[j,:2]-p[i,:2]
                return math.cos(math.atan2(dy,dx)-p[i,2])
            facing=align(old)
            r[i]+=.30*(align(new)-facing)
            if actions[i].mean()>.1 and facing>.45:
                r[i]+=4*max(0,dist0-dist1)
                if contact:r[i]+=12*max(0,radii1[j]-radii0[j])
            r[i]-=8*max(0,max(0,radii1[i]-.32)-max(0,radii0[i]-.32))
            if radii1[i]>.40:r[i]-=.08
        return r

def rule(obs):
    l,c,r,pl,pf,pr=obs[:6]
    if c>.60 or (l>.60 and r>.60):return np.array([-.65,-.65])
    if l>.60:return np.array([.5,-.4])
    if r>.60:return np.array([-.4,.5])
    if max(pl,pf,pr)<.04:return np.array([.35,-.35])
    # Turn proportionally toward strongest side channel, advance with front return.
    diff=float(np.clip(pl-pr,-1.,1.))
    v=.25+.70*pf
    return np.clip([v-.7*diff,v+.7*diff],-1,1)

def opponent_action(mode,obs,rng,actor=None):
    if mode=="idle":return np.zeros(2)
    if mode=="forward":return np.ones(2)*.8
    if mode=="random":return rng.uniform(-1,1,2)
    if mode=="rule":return rule(obs)
    if mode=="policy":return actor.act(obs)
    raise ValueError(mode)
