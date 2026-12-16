"""Offline mathematical checks of measured write and read operations on Atlas."""
from .state_effect import *
import math
def roundbf(x):
    a=np.asarray(x,dtype='<f4')
    assert np.all(np.isfinite(a))
    z=a.view('<u4')
    return ((z+0x7fff+((z>>16)&1))&np.uint32(0xffff0000)).view('<f4')
def fp8lut():
    j=np.arange(256)
    exp=(j>>3)&15;m=(j&7)
    vals=np.where(exp!=0,1+m/8,m/8)*np.exp2(np.maximum(1,exp)-7)
    v=np.where(j<128,vals,-vals)
    v[[127,255]]=np.nan
    return v.astype('f4')
def loadweights(source='writer'):
    digests={}
    with (WORK/'audit/tensors.jsonl').open() as f:
        for line in f:
            t=json.loads(line)
            if isinstance(t[0],str):digests[t[0]]=t[6]
    out={}
    with (WORK/'audit'/(source+'.bin')).open('rb') as f:
        while hdr:=f.readline():
            key,n,shape,enc,dtype,signature,layout,planes=json.loads(hdr)
            blob=f.read(n)
            assert sha(blob)==signature==digests[key]
            if enc==1:
                assert dtype==3;v=bf(blob)
            else:
                size=math.prod(shape)
                if enc==3:
                    assert layout==['affine','fwht128'] and planes==[['codes',8,1,1],['scale',3,1,128]]
                    v=np.frombuffer(blob[:size],'i1').reshape(-1,128)*bf(blob[size:])[:,None]
                else:
                    assert enc in [0,2] and layout==['affine',''] and planes[0]==['codes',4,1,1]
                    n=planes[1][-1];assert planes[1]==['scale',1,1,n]
                    v=fp8lut()[np.frombuffer(blob[:size],'u1')].reshape(-1,n)*np.frombuffer(blob[size:],'<f4')[:,None]
            assert np.isfinite(v).all()
            out[key]=v.reshape(shape)
    return out
def had():
    H=np.array([[1.]],dtype='f4')
    while len(H)<128:H=np.block([[H,H],[H,-H]])
    return H
def rot(x):return (x.reshape(-1,128)@had()).reshape(x.shape)
def sigmoid(t):return 1/(1+np.exp(-np.clip(t,-80.,80.)))
def normalize(x):return x/np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+np.float32(1e-6))
def final(W,x):
    N=normalize(x.reshape(-1,4,2048)).reshape(-1,8192)*(W['output_hc_norm.weight']+1)
    z=N@W['output_hc_down.weight'].T/4
    bottleneck=z*sigmoid(z)
    g=sigmoid(bottleneck@W['output_hc_up.weight'].T)
    y=(g*N).reshape(-1,4,2048).mean(1)
    return y,g,N,bottleneck
