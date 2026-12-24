"""Small fully connected networks and Adam, implemented with NumPy."""
import numpy as np

class MLP:
    """ReLU hidden layers and linear outputs. Supports arbitrary batch size."""
    def __init__(self, sizes, rng):
        self.sizes=tuple(sizes)
        self.params=[]
        for i,(n,m) in enumerate(zip(sizes,sizes[1:])):
            scale=np.sqrt((2.0 if i<len(sizes)-2 else 0.1)/n)
            self.params.extend([rng.normal(0,scale,(n,m)).astype(np.float32),
                                np.zeros(m,dtype=np.float32)])

    def forward(self,x,cache=False):
        x=np.asarray(x,dtype=np.float32)
        activations=[x]
        pre=[]
        for i in range(0,len(self.params),2):
            z=x@self.params[i]+self.params[i+1]
            pre.append(z)
            x=np.maximum(z,0) if i<len(self.params)-2 else z
            activations.append(x)
        return (x,(activations,pre)) if cache else x

    def backward(self,cache,grad):
        """Vector-Jacobian product: grad is already scaled by the loss."""
        acts,pre=cache
        grads=[None]*len(self.params)
        for layer in reversed(range(len(pre))):
            if layer<len(pre)-1:
                grad=grad*(pre[layer]>0)
            i=2*layer
            grads[i]=acts[layer].T@grad
            grads[i+1]=grad.sum(axis=0)
            grad=grad@self.params[i].T
        return grads

    def copy_from(self,other):
        for dst,src in zip(self.params,other.params):
            dst[...] = src

    @property
    def n_params(self):
        return sum(p.size for p in self.params)

class Adam:
    def __init__(self,model,lr=0.001):
        self.model=model
        self.lr=lr
        self.m=[np.zeros_like(p) for p in model.params]
        self.v=[np.zeros_like(p) for p in model.params]
        self.t=0

    def step(self,grads,max_norm=1.0):
        norm=np.sqrt(sum(float(np.sum(g*g,dtype=np.float64)) for g in grads))
        if not np.isfinite(norm):
            raise FloatingPointError("Non-finite gradient")
        scale=min(1.0,max_norm/(norm+1e-12))
        self.t+=1
        for p,m,v,g in zip(self.model.params,self.m,self.v,grads):
            g=g*scale
            m*=.9; m+=.1*g
            v*=.999; v+=.001*g*g
            p-=self.lr*(m/(1-.9**self.t))/(np.sqrt(v/(1-.999**self.t))+1e-8)
