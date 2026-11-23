import numpy as np
import pytest
from scipy.linalg import sqrtm
from publication_head_fid_verification import covariance_support_fid


def test_singular512_dimensional_covariance_against_known_scaling():
    rng=np.random.RandomState(33)
    a=rng.normal(size=(157,512));b=1.2*a+.1
    expected=np.square(a.mean(0)-b.mean(0)).sum()+.2**2*np.trace(np.cov(a,rowvar=False))
    actual,evidence=covariance_support_fid(a,b)
    assert actual==pytest.approx(expected,abs=1e-9)
    assert evidence['covariance_ranks']==[156,156]
    assert covariance_support_fid(a,a)[0]==pytest.approx(0,abs=1e-9)


def test_full_rank_covariance_matches_direct_scipy():
    rng=np.random.RandomState(7);a,b=rng.normal(size=(80,7)),rng.normal(size=(80,7))
    ca,cb=np.cov(a,rowvar=False),np.cov(b,rowvar=False)
    expected=np.square(a.mean(0)-b.mean(0)).sum()+np.trace(ca+cb-2*sqrtm(ca@cb))
    actual,evidence=covariance_support_fid(a,b)
    assert actual==pytest.approx(expected,abs=1e-10)
    assert evidence['covariance_ranks']==[7,7]
