"""Measure isolated command buffers; never publish the diagnostic copy."""
import ctypes as ct
import json
import numpy as np
from .core import Network
from .lineage import HOME,DATA
from .monitor import now
from .atlas import PAUSE

def run(engine):
    folder=(HOME/"live").resolve()
    head=json.loads((folder/"report.json").read_text())
    with (DATA/"train.txt").open("rb") as f:
        f.seek(head['cursor']-1)
        prev=f.read(1)[0]
        data=f.read(256)
    with Network(checkpoint=folder/"model.npz",engine=engine) as n:
        events=[]
        for c in data:
            if c==prev:
                events.append(PAUSE)
            events.append(c-32)
            prev=c
        args=np.array([((n.seed+0x9E3779B9*(n.time+i+1))&0xffffffff,0,c+256,0)
                       for i,c in enumerate(events)],np.uint32)
        us=np.empty((len(args),3),np.float64)
        fn=n.lib.profile
        fn.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_void_p]
        if fn(n.handle,args.ctypes.data,len(args),us.ctypes.data):
            raise RuntimeError(n.lib.reason())
        n.time+=len(args)
        n.audit()
        r=dict(at=now(),engine=engine,kernel=n.kernel_hash,stage=head['stage'],
               kernels=['propagate','dendrite','neuron'],ticks=len(args),
               p50_us=np.median(us[16:],axis=0).round(2).tolist(),
               p90_us=np.percentile(us[16:],90,axis=0).round(2).tolist())
        print(r)
if __name__=='__main__':
    import sys
    run(sys.argv[1] if len(sys.argv)>1 else 'DRN-4')
