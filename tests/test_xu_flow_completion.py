# 役割: 公式DFCへの入力順・フロー単位・欠損値の遮断・水温輸送を検証する。
import numpy as np
import pytest
pytest.importorskip('cv2')
from src.models.xu_flow_completion import resize_flow, initialize_flow, context_tensor
from visualize.validate_jcope_dfc import flow_holes, propagate_observations


def test_resize_units_and_context():
    f=np.zeros((2,16,16),np.float32);f[0]=4;f[1]=-2
    small=resize_flow(f,(8,8))
    np.testing.assert_allclose(small[0],2);np.testing.assert_allclose(small[1],-1)
    flows=np.stack([f+i for i in range(8)]);holes=np.zeros((8,16,16),bool)
    holes[1]=True
    x=context_tensor(flows,holes,0)
    assert x.shape==(33,16,16)
    np.testing.assert_array_equal(x[:2],f)
    np.testing.assert_array_equal(x[15:17],f)
    np.testing.assert_array_equal(x[18:20],flows[1])
    assert x[20].all()


def test_hole_values_never_used_and_all_missing():
    f=np.ones((2,32,32),np.float32);m=np.zeros((32,32),bool);m[8:24,8:24]=True
    other=f.copy();other[:,m]=9999
    np.testing.assert_allclose(initialize_flow(f,m),initialize_flow(other,m))
    np.testing.assert_allclose(initialize_flow(f,m),1,atol=1e-5)
    assert not initialize_flow(f,np.ones_like(m)).any()


def test_adjacent_propagation_and_no_target_observation_gate():
    y,x=np.indices((16,16))
    sst=np.stack([x+2*y+i for i in range(3)]).astype(float)
    masks=np.ones_like(sst,bool);masks[-1]=False
    f=np.zeros((2,2,16,16),np.float32);f[:,0]=1
    b=-f
    candidate,count,individual=propagate_observations(sst,masks,f,b,.1)
    assert count[5,5]==2
    assert individual[0,5,5]==sst[0,5,3]
    assert individual[1,5,5]==sst[1,5,4]
    hidden_sst=sst.copy();hidden_sst[-1]=9999
    np.testing.assert_allclose(candidate,propagate_observations(hidden_sst,masks,f,b,.1)[0],equal_nan=True)


def test_destination_hole_is_excluded():
    f=np.zeros((2,16,16),np.float32);f[0]=2
    a=np.ones((16,16),bool);b=a.copy();b[5,7]=False
    holes=flow_holes(f,a,b,0)
    assert holes[5,5] and holes[:,-2:].all()
