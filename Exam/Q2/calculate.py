"""Numerical work for ELEC 5404 Q2. Run with Python 3 and NumPy."""
import numpy as np
from dataclasses import dataclass

suffix = 127
r = suffix % 19
lr = eta = (4+r)/100
alpha = (50+r)/100
data = [(0, 2), (1, 4)]
wnames = ['v0','v1','v2','w0','w1','u0','u1']
w0 = np.array([0.,4.,-1.,0.,2.,1.,.1])

@dataclass
class Sample:
    x: int
    d: int
    net: np.ndarray
    z: np.ndarray
    y: float
    e: float
    E: float
    J: np.ndarray
    g: np.ndarray

def feed(w,x,d):
    b,v1,v2,a1,t1,a2,t2=w
    net=np.array([a1+t1*x,a2+t2*x])
    z=1/(1+np.exp(-net))
    y=b+v1*z[0]+v2*z[1]
    e=y-d
    a,b=[v1,v2]*z*(1-z)
    J=np.array([1.,z[0],z[1],a,a*x,b,b*x])
    return Sample(x,d,net,z,y,e,e*e/2,J,e*J)

@dataclass
class Batch:
    w: np.ndarray
    rows: list
    g: np.ndarray
    E: float
    norm2: float

def batch(w):
    rows=[feed(w,x,d) for x,d in data]
    g=sum(row.g for row in rows)
    return Batch(w,rows,g,sum(row.E for row in rows),g@g)

# (a) Continue from the printed, rounded weights in Appendix A, Exercise 1.
a_last_g=np.array([-1.050,-.932,-.785,-.422,-.422,.188,.188])
a_start=np.array([.178,4.130,-.868,.115,2.042,.967,.081])
a_prev=-.1*a_last_g  # Exercise 1 used step 0.1 and no momentum.
a1=feed(a_start,*data[0])
da1=-lr*a1.g + alpha*a_prev
a_mid=a_start+da1
a2=feed(a_mid,*data[1])
da2=-lr*a2.g + alpha*da1
a_end=a_mid+da2
af=batch(a_end)

# (b) Exercise 2, pp. 7-8. Keep its first step (0.1) and rounded g0.
g0=np.array([-1.957,-1.446,-1.454,-1.245,-.514,.374,.230])
h0=-g0
b_start=np.array([.1957,4.1446,-.8546,.1245,2.0514,.9626,.077])
assert np.allclose(w0+.1*h0,b_start)
b1=batch(b_start)
gamma1=b1.norm2/(g0@g0)
h1=-b1.g+gamma1*h0
b2=batch(b1.w+eta*h1)
gamma2=b2.norm2/b1.norm2
h2=-b2.g+gamma2*h1
b3=batch(b2.w+eta*h2)

# (c) Restart from w0 and compute the full batch at each step.
# Training slides, p. 37. DFP inverse Hessian approximation.
def dfp(B,s,q):
    p=B@q
    return B+np.outer(s,s)/(s@q)-np.outer(p,p)/(q@p)

I=np.eye(7)
c0=batch(w0)
t0=-I@c0.g
s0=eta*t0
c1=batch(w0+s0)
q0=c1.g-c0.g
B1=dfp(I,s0,q0)
t1=-B1@c1.g
s1=eta*t1
c2=batch(c1.w+s1)
q1=c2.g-c1.g
B2=dfp(B1,s1,q1)

if __name__=='__main__':
    np.set_printoptions(precision=8,suppress=True,linewidth=135)
    print('suffix, remainder, lambda, alpha, eta',suffix,r,lr,alpha,eta)
    for k in ('a_last_g','a_start','a_prev','a1','da1','a_mid','a2','da2','a_end','af',
              'g0','h0','b1','gamma1','h1','b2','gamma2','h2','b3',
              'c0','t0','s0','c1','q0','B1','t1','s1','c2','q1','B2'):
        print(k,globals()[k])
    print('DFP denominators',s0@q0,q0@q0,s1@q1,q1@B1@q1)
    print('DFP secant residuals',np.max(abs(B1@q0-s0)),np.max(abs(B2@q1-s1)))
