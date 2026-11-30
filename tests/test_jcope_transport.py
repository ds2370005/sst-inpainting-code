# 役割: 水温輸送の向きと、隠した正解が入力に漏れないことを検証する。
import numpy as np
from visualize.validate_jcope_transport import baseline_and_inputs, transport, metrics


def test_hidden_truth_does_not_change_inputs():
    rng=np.random.default_rng(42)
    sst=rng.normal(20,1,(9,32,32)).astype('float32')
    mask=rng.random(sst.shape)>.4
    other=sst.copy();other[~mask]=9999
    b,f=baseline_and_inputs(sst,mask)
    b2,f2=baseline_and_inputs(other,mask)
    np.testing.assert_array_equal(b,b2)
    np.testing.assert_array_equal(f,f2)


def test_transport_direction_and_missing_source():
    y,x=np.indices((32,32));source=x+2*y
    mask=np.ones((32,32),bool);mask[10:15,10:15]=False
    backward=np.zeros((2,32,32));backward[0]=-4;backward[1]=-2
    candidate,valid,fb=transport(source,mask,backward,-backward,1)
    assert candidate[20,20]==source[18,16]
    assert not valid[12,14]
    assert not valid[:2].any()
    assert np.all(fb[valid]==0)
    source2=source.copy();source2[~mask]=9999
    np.testing.assert_allclose(candidate,transport(source2,mask,backward,-backward,1)[0],equal_nan=True)


def test_no_candidates():
    a=np.zeros((8,8));f=np.zeros((2,8,8))
    candidate,valid,_=transport(a,np.zeros_like(a,bool),f,f,1)
    assert not valid.any()
    assert metrics(candidate,a,np.ones_like(a,bool))['rmse_c'] is None
