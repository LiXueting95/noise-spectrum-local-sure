"""Generate all observations, full-frame candidate maps and sufficient statistics."""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

cv2.setNumThreads(1)
FIELDS = ('white','horizontal','isotropic','quadrants','ramp')
PROBES = ('white','simulator','globalFFT','blockFFT','pair')
LEVELS = (15,25,40,60,75)
CLASSIC = ('raw','g065','g125','g225','gx','gy','local18','local35')
BANK = CLASSIC + tuple(f'ffd{i}' for i in LEVELS)
SIZE = 128
STEP = .01
FILES = sorted(Path('data').glob('*/*.png'))


def crop(i):
    x = np.array(Image.open(FILES[i]), dtype=np.float32)
    r,c = [(d-SIZE)//2 for d in x.shape]
    return x[r:r+SIZE,c:c+SIZE].copy()


def noise(rng, field):
    """Unit marginal variance. The stationary fields use periodic boundaries."""
    def white():
        return rng.standard_normal((SIZE,SIZE),dtype=np.float32)

    def blur(x, axis):
        return (np.roll(x,1,axis)+2*x+np.roll(x,-1,axis))/np.float32(np.sqrt(6))

    w = white()
    if field == 'white':
        return w
    h = blur(white(),1)
    if field == 'horizontal':
        return h
    iso = blur(blur(white(),0),1)
    if field == 'isotropic':
        return iso
    if field == 'ramp':
        t = np.linspace(0, np.pi/2, SIZE, dtype=np.float32)
        return w*np.cos(t) + iso*np.sin(t)
    if field == 'quadrants':
        v = blur(white(),0)
        m = SIZE//2
        return np.block([[w[:m,:m],h[:m,m:]],[v[m:,:m],iso[m:,m:]]])
    raise ValueError(field)


def calibration(rng, field, sigma):
    # Two independent exposures of a uniform field in floating point.
    a = 128. + sigma*noise(rng, field)
    b = 128. + sigma*noise(rng, field)
    return (a-b)/np.float32(np.sqrt(2))


def blocks(x, side):
    h,w = x.shape[-2:]
    return x.reshape(*x.shape[:-2],h//side,side,w//side,side).swapaxes(-2,-3)


def phase(p, w, side):
    """Retain the exact DFT modulus in each block, including the DC magnitude."""
    fw = np.fft.fft2(blocks(w,side))
    fp = np.abs(np.fft.fft2(blocks(p,side)))
    z = np.fft.ifft2(fp*np.exp(1j*np.angle(fw))).real
    return z.swapaxes(-2,-3).reshape(p.shape).astype(np.float32)


def observation(i, rep, field, sigma=25):
    # Repetition and dataset index identify independent SeedSequence streams.
    seeds = np.random.SeedSequence([9061,i,rep,FIELDS.index(field),sigma]).spawn(4)
    a,b,c,d = map(np.random.default_rng,seeds)
    x = crop(i)
    y = x + sigma*noise(a,field)
    p = calibration(b,field,sigma)
    w = sigma*noise(c,'white')
    q = sigma*noise(d,field)
    probes = np.stack([w,q,phase(p,w,SIZE),phase(p,w,32),p])
    return x,y,probes


def classic(y):
    def smooth(sx,sy):
        return cv2.GaussianBlur(y,(0,0),sigmaX=sx,sigmaY=sy,
                                borderType=cv2.BORDER_REFLECT_101)
    mu = cv2.blur(y,(7,7))
    var = np.maximum(cv2.blur(y*y,(7,7))-mu*mu, 0.)
    def shrink(k):
        return mu+(y-mu)*np.maximum(0,1-k*k/np.maximum(var,1.e-6))
    return np.stack([y, smooth(.65,.65), smooth(1.25,1.25), smooth(2.25,2.25),
                     smooth(1.5,.35), smooth(.35,1.5), shrink(18), shrink(35)])


def predict(inputs, net=None):
    base = np.stack([classic(z) for z in inputs])
    if net is None:
        return base
    return np.concatenate([base,net(inputs,LEVELS)],axis=1)


def maps(y, probes, net=None, step=STEP):
    """No clean input. Returns candidates and scores up to a common offset."""
    inputs = np.concatenate((y[None],y+step*probes))
    f = predict(inputs,net)
    fit = (f[0]-y)**2
    correction = (2/step)*probes[:,None]*(f[1:]-f[0])
    return f[0],fit[None]+correction


def reduce_maps(d,side=16):
    return blocks(d,side).mean(axis=(-1,-2),dtype=np.float64).astype(np.float32)


def run_one(i,rep,field,net):
    x,y,p = observation(i,rep,field)
    f,s = maps(y,p,net)
    values = np.concatenate([((f-x)**2)[None],s])
    stats = reduce_maps(values)
    assert np.isfinite(stats).all()
    return stats


def get_model(threads=4):
    from network import FFDNet,torch
    torch.set_num_threads(threads)
    return FFDNet()


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('--threads',type=int,default=4)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--out',default='results')
    args = cli.parse_args()
    net = get_model(args.threads)
    assert len(FILES)==80
    if args.smoke:
        stats = run_one(0,0,'white',net)
        assert stats.shape==(6,13,8,8)
        print('Candidate PSNR',dict(zip(BANK,np.round(10*np.log10(255**2/stats[0].mean((1,2))),3).tolist())))
        return
    root = Path(args.out)
    root.mkdir(exist_ok=True,parents=True)
    t = time.monotonic()
    for field in FIELDS:
        for rep in range(3):
            path = root/f'{field}_{rep}.npz'
            if path.exists():
                print('Already exists',path,flush=True)
                continue
            runs = np.stack([run_one(i,rep,field,net) for i in range(len(FILES))])
            np.savez_compressed(path,stats=runs,files=[str(p) for p in FILES],
                                probes=PROBES,bank=BANK)
            print(field,rep,runs.shape,round(time.monotonic()-t,1),'s',flush=True)


if __name__ == '__main__':
    main()
