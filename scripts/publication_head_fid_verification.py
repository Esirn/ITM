"""Independent FID verification from covariance eigensystems, including singular cases."""
import numpy as np


def covariance_support_fid(real, generated):
    a,b=[np.asarray(x,dtype=np.float64) for x in (real,generated)]
    if a.shape!=b.shape or a.ndim!=2 or len(a)<2 or not all(np.isfinite(x).all() for x in (a,b)):
        raise ValueError('Finite paired embedding populations required')
    covariances=[np.cov(x,rowvar=False) for x in (a,b)]
    factors=[];ranks=[];tolerances=[]
    for covariance in covariances:
        values,vectors=np.linalg.eigh(covariance)
        tolerance=np.finfo(np.float64).eps*len(values)*max(float(values.max()),1.)
        if values.min() < -tolerance:raise ValueError('Covariance not positive semidefinite')
        selected=values>tolerance
        factors.append(vectors[:,selected]*np.sqrt(values[selected]))
        ranks.append(int(selected.sum()));tolerances.append(float(tolerance))
    # Factors reconstruct each covariance on its support. Avoid a square root of
    # the nonsymmetric512x512 product, whose null-space roundoff is amplified.
    trace_root=np.linalg.svd(factors[0].T@factors[1],compute_uv=False).sum()
    value=np.square(a.mean(0)-b.mean(0)).sum()+np.trace(covariances[0])+np.trace(covariances[1])-2*trace_root
    if value < -1e-8:raise ValueError('Negative FID beyond roundoff')
    return float(max(value,0)),dict(covariance_ranks=ranks,dimension=a.shape[1],sources=len(a),support_eigenvalue_tolerances=tolerances)
