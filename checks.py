"""Algebraic checks on tiny matrices and image operators."""
import numpy as np
from experiment import observation, blocks, maps, CLASSIC, calibration, noise


def check():
    g = np.random.default_rng(203)
    n = 12
    a = g.normal(size=(n,n))/n
    l = g.normal(size=(n,n))/np.sqrt(n)
    c = l@l.T
    mask = np.diag([1.]*4+[0.]*8)
    # Scaled columns form a cubature rule with exactly the required moment.
    probes = np.sqrt(n)*l.T
    y = g.normal(size=n)
    eps = .01
    t = np.mean([z@mask@(a@(y+eps*z)-a@y)/eps for z in probes])
    assert abs(t-np.trace(mask@a@c)) < 1e-10
    x,y,p = observation(0,0,'quadrants')
    assert all(not np.shares_memory(x,b) for b in (y,p))
    np.testing.assert_allclose(np.abs(np.fft.fft2(p[2])),np.abs(np.fft.fft2(p[4])),rtol=2e-4,atol=.01)
    np.testing.assert_allclose(np.abs(np.fft.fft2(blocks(p[3],32))),
                               np.abs(np.fft.fft2(blocks(p[4],32))),rtol=2e-4,atol=.01)
    f,s = maps(y,p)
    np.testing.assert_allclose(s[:,0],2*p*p,atol=.25,rtol=.001)
    assert f.shape==(len(CLASSIC),128,128)
    g1,g2 = [np.random.default_rng(145) for _ in range(2)]
    np.testing.assert_allclose(calibration(g1,'ramp',25),
        25*(noise(g2,'ramp')-noise(g2,'ramp'))/np.sqrt(2),atol=3e-5)
    print('PASS: local trace, FFT magnitudes, identity divergence, dimensions and calibration offset')


if __name__=='__main__':
    check()
