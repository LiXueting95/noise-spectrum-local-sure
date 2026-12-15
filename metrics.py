"""Select only from scores, then evaluate the chosen candidate(s)."""
import numpy as np
from experiment import blocks


def psnr(mse):
    return 10*np.log10(255.**2/mse)


def coarsen(v,side):
    return blocks(v,side).mean(axis=(-2,-1),dtype=np.float64)


def evaluate(truth,score):
    # Arrays are (candidate, tile row, tile col). No label enters the argmin.
    ids = score.argmin(axis=0)
    best = truth.argmin(axis=0)
    loss = np.take_along_axis(truth,ids[None],axis=0)[0]
    gain = psnr(loss.mean())
    return gain, psnr(truth.min(axis=0).mean())-gain, np.mean(ids==best)
