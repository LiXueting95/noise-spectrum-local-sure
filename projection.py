"""Predict linear contrast bias exactly for the four-quadrant field.

The first part uses only the known covariance and the response of the linear
filter to basis images. The second part reads the independently generated maps.
"""
import numpy as np
import pandas as pd
from experiment import cv2, PROBES, SIZE
from analyze import get_map, ROOT
from metrics import coarsen


def geometric():
    m = SIZE//2
    # Response of the width-1.25 separable operator including reflected edges.
    eye = np.eye(SIZE,dtype=np.float32)
    a = cv2.GaussianBlur(eye,(0,1),1.25,borderType=cv2.BORDER_REFLECT_101).T.astype(float)
    rng = np.random.default_rng(5)
    x = rng.normal(size=eye.shape).astype('f')
    np.testing.assert_allclose(np.einsum('ij,jk,lk->il',a,x,a),cv2.GaussianBlur(x,(0,0),1.25),atol=2.e-6)
    # tr(M A C) contracts each filter row with the corresponding covariance row.
    # For lag d the fraction of all ordered pairs staying inside one specific
    # quadrant is (m-|dy|)(m-|dx|) / SIZE^2. Cross-quadrant covariance is zero.
    def ac(k):
        return (1,2/3,1/6)[abs(k)]
    def corr(k,blurred):
        return ac(k) if blurred else float(k==0)
    output = np.zeros((3,4))
    for dy in range(-2,3):
        for dx in range(-2,3):
            yy,xx = np.indices((SIZE,SIZE))
            v,u = (yy+dy)%SIZE,(xx+dx)%SIZE
            weight = a[yy,v]*a[xx,u]
            rho = np.array([corr(dy,q>=2)*corr(dx,q%2) for q in range(4)])
            pooled = (m-abs(dy))*(m-abs(dx))*rho.sum()/SIZE**2
            where = (yy//m)*2+xx//m
            matched = rho[where]*(where==((v//m)*2+u//m))
            for j,c in enumerate([int(dx==0 and dy==0),pooled,matched]):
                output[j] += coarsen((c-matched)*weight,m).ravel()
    # The identity term cancels because all three covariances have the same diagonal.
    return 2*25**2*output


def measured():
    d = np.concatenate([get_map('quadrants',r) for r in range(3)])
    delta = d[:,:,2]-d[:,:,0]
    err = delta[:,1:]-delta[:,:1]
    return coarsen(err,4).mean(axis=0).reshape(5,4)


if __name__=='__main__':
    theory = geometric()
    empirical = measured()
    rows=[]
    for j,name in enumerate(('white','globalFFT','pair')):
        for b,quad in enumerate(('W','H','V','I')):
            rows.append([name,quad,theory[j,b],empirical[PROBES.index(name),b]])
    out = pd.DataFrame(rows,columns=['probe','quadrant','expected','measured'])
    out.to_csv(ROOT/'projection.csv',index=False,float_format='%.7f')
    print(out.round(3))
