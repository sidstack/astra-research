"""Verify every bounded projection and the vocabulary subset against prior read-only digests."""
import json,sys
import numpy as np
from .writers import sha,WORK,bf,loadweights
from .state import actions
from .readtrace import head
from .screen import tensor_info
def vocabulary(src=None):
    with (src or WORK/'audit/letters.bin').open('rb') as f:
        ids,tokens,emb,out,dig=json.loads(f.readline())
        data=f.read()
        assert len(data)==len(ids)*6176 and sha(data)==dig
    inv=tensor_info()
    assert emb==inv['token_embd.weight'][6] and out==inv['output.weight'][6]
    assert len(tokens)==len(ids)<=112 and tokens[:94]==list(map(chr,range(33,127)))
    x=np.frombuffer(data,'u1').reshape(len(ids),6176)
    U=bf(x[:,:4096].copy().tobytes()).reshape(-1,2048)
    s=bf(x[:,6144:].copy().tobytes()).reshape(-1,16)
    D=(x[:,4096:6144].view('i1').reshape(-1,16,128)*s[:,:,None]).reshape(-1,2048)
    assert np.all(np.isfinite(U)) and np.all(np.isfinite(D))
    assert np.array_equal(head(),D[15:19])
    words,A=actions()
    assert np.array_equal(A,D[[tokens.index(a) for a in words]])
    return tokens,U,D,ids
def check():
    folder=WORK/'audit';info=tensor_info()
    with (folder/'receiver.raw').open('rb') as f:
        for b in (23,31,35,39):
            for op in (['v'] if b==23 else ['v','k','k_norm']):
                k,n,shape,enc,dtype,dig,lay,pl=json.loads(f.readline())
                assert k==f'blk.{b}.attn_{op}.weight' and info[k][2:6]==[n,shape,enc,dtype]
                assert sha(f.read(n))==dig==info[k][6]
        pos=f.tell()
        tail=f.read()
        f.seek(0)
        main=f.read(pos)
    (folder/'letters.tmp').write_bytes(tail)
    names,U,D,ids=vocabulary(folder/'letters.tmp')
    assert all(not (folder/(name+'.bin')).exists() for name in ('receiver','letters'))
    (folder/'receiver.bin').write_bytes(main)
    (folder/'letters.tmp').rename(folder/'letters.bin')
    assert len(loadweights('receiver'))==10
    print('verified',len(main),len(tail),len(names),sha(main),sha(tail))
    assert (folder/'receiver.raw').read_bytes()==main+tail
    (folder/'receiver.raw').unlink()
if __name__=='__main__':check()
