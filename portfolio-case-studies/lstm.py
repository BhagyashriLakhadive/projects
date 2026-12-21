"""A small, real NumPy LSTM for an offline reproducible sequence experiment."""
import numpy as np


class LSTM:
    def __init__(self, features, hidden=12, seed=21):
        r=np.random.default_rng(seed)
        self.hidden=hidden
        self.w=r.normal(0,.12,(features+hidden,4*hidden))
        self.b=np.zeros(4*hidden);self.b[hidden:2*hidden]=1
        self.v=r.normal(0,.1,(hidden,1));self.c=np.zeros(1)
    @staticmethod
    def sigmoid(x):
        return 1/(1+np.exp(-np.clip(x,-40,40)))
    def forward(self,x,cache=False):
        h=np.zeros((len(x),self.hidden)); c=h.copy(); memory=[]
        for xt in x.transpose(1,0,2):
            joined=np.concatenate([xt,h],axis=1)
            i,f,o,g=np.split(joined@self.w+self.b,4,axis=1)
            i,f,o=map(self.sigmoid,(i,f,o));g=np.tanh(g)
            next_c=f*c+i*g
            if cache: memory.append((joined,c,i,f,o,g,next_c))
            h=o*np.tanh(next_c);c=next_c
        return (h@self.v+self.c).ravel(),h,memory
    def predict(self,x):
        return self.forward(x)[0]
    def fit(self,x,y,epochs=22,batch=32,lr=.006,seed=9):
        params=[self.w,self.b,self.v,self.c]
        m=[np.zeros_like(p) for p in params];v=[np.zeros_like(p) for p in params]
        rng=np.random.default_rng(seed);t=0;history=[]
        for epoch in range(epochs):
            for ids in np.array_split(rng.permutation(len(x)),int(np.ceil(len(x)/batch))):
                yp,h,mem=self.forward(x[ids],True);dy=(2*(yp-y[ids])/len(ids))[:,None]
                dv=h.T@dy;dc=dy.sum(0);dh=dy@self.v.T
                dw=np.zeros_like(self.w);db=np.zeros_like(self.b);dc_state=np.zeros_like(dh)
                for joined,c,i,f,o,g,nc in reversed(mem):
                    tc=np.tanh(nc); dcs=dc_state+dh*o*(1-tc**2)
                    raw=np.concatenate([dcs*g*i*(1-i),dcs*c*f*(1-f),
                                        dh*tc*o*(1-o),dcs*i*(1-g**2)],axis=1)
                    dw+=joined.T@raw;db+=raw.sum(0);dh=(raw@self.w.T)[:,-self.hidden:]
                    dc_state=dcs*f
                t+=1
                for j,(p,grad) in enumerate(zip(params,[dw,db,dv,dc])):
                    grad=np.clip(grad,-1,1);m[j]=.9*m[j]+.1*grad;v[j]=.999*v[j]+.001*grad**2
                    p-=lr*(m[j]/(1-.9**t))/(np.sqrt(v[j]/(1-.999**t))+1e-8)
            history.append(float(np.mean((self.predict(x)-y)**2)))
        return history
