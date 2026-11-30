# 役割: JCOPEによるRAFT診断の正解移動・評価範囲・欠損除外を検証する。
import numpy as np
import pytest
from visualize.visualize_raft_jcope_check import select_patch, translated_pair, score_flow


@pytest.mark.parametrize('dx,dy', [(4,2), (-4,-2), (0,0)])
def test_translation_and_score(dx, dy):
    source = np.arange(32*32, dtype=np.float32).reshape(32,32)
    destination, truth, mask = translated_pair(source, dx, dy, 3)
    ys, xs = np.nonzero(mask)
    np.testing.assert_array_equal(destination[ys+dy,xs+dx], source[ys,xs])
    stats, error = score_flow(truth, truth, mask)
    assert stats['epe_mean_px'] == 0
    assert np.isnan(error[~mask]).all()
    if dx > 0:
        assert np.all(destination[:,:dx] == source.mean())
    bad = truth.copy(); bad[:,mask] = np.nan
    with pytest.raises(ValueError):
        score_flow(bad, truth, mask)


def test_ocean_patch_selection():
    field = np.full((280,280), np.nan, dtype=np.float32)
    field[10:266,12:268] = 20
    patch, origin = select_patch(field)
    assert origin == (10,12)
    assert patch.shape == (256,256)
    with pytest.raises(ValueError):
        select_patch(field, origin=(0,0))


def test_temporal_warp_direction():
    from visualize.visualize_raft_jcope_check import temporal_measure, summarize_temporal
    y,x=np.indices((32,32))
    source=(x+2*y).astype(np.float32)
    dst,truth,mask=translated_pair(source,4,2,5)
    valid=np.ones_like(mask)
    support,residual,fb=temporal_measure(source,dst,truth,-truth,valid,valid,mask)
    stats=summarize_temporal(source,dst,residual,fb,support)
    assert stats['mae_after_c']==0
    assert stats['mae_before_c']>0
    assert stats['forward_backward_mean_px']==0


def test_cloud_seed_and_empty_score(tmp_path):
    from visualize.visualize_raft_jcope_check import load_cloud_masks
    masks=np.ones((1,1,3,256,256),dtype=np.float32)
    masks[:,:,0,:50]=0
    masks[:,:,1,80:180]=0
    path=tmp_path/'masks.npz'
    np.savez(path,mask_volume=masks)
    a,b,indices=load_cloud_masks(path,42)
    assert indices==load_cloud_masks(path,42)[2]
    assert not np.array_equal(a,b)
    stats,error=score_flow(np.zeros((2,256,256)),np.zeros((2,256,256)),np.zeros((256,256),bool))
    assert stats['pixels']==0 and stats['epe_mean_px'] is None
    assert np.isnan(error).all()


@pytest.mark.parametrize('layout', ['unbatched', 'batched', 'frames'])
def test_saved_preview_mask_layouts(tmp_path, layout):
    """保存形式が異なっても、同じシードで同じ時刻のマスクを抽出する。"""
    from visualize.visualize_raft_jcope_check import load_cloud_masks
    frames = np.ones((9,256,256), dtype=np.uint8)
    for i in range(9):
        frames[i, i*20:i*20+30, :100] = 0
    arrays = dict(frames=frames, unbatched=frames[None], batched=frames[None,None])
    reference = tmp_path/'reference.npz'
    candidate = tmp_path/'candidate.npz'
    np.savez(reference, mask_volume=frames)
    np.savez(candidate, mask_volume=arrays[layout])
    expected = load_cloud_masks(reference,42)
    actual = load_cloud_masks(candidate,42)
    assert actual[2] == expected[2]
    np.testing.assert_array_equal(actual[0], expected[0])
    np.testing.assert_array_equal(actual[1], expected[1])


def test_invalid_mask_layout_reports_shape(tmp_path):
    from visualize.visualize_raft_jcope_check import load_cloud_masks
    path = tmp_path/'invalid.npz'
    np.savez(path, mask_volume=np.ones((2,9,256,256), dtype=np.uint8))
    with pytest.raises(ValueError, match=r'\(2, 9, 256, 256\)'):
        load_cloud_masks(path,42)


def test_temporal_evaluation_includes_hidden_pixels():
    """入力が全欠損でも、隠す前の水温から全域の残差を計算できる。"""
    from visualize.visualize_raft_jcope_check import temporal_measure
    source=np.arange(64,dtype=float).reshape(8,8)
    flow=np.zeros((2,8,8))
    hidden=np.zeros((8,8),bool)
    mask,residual,fb=temporal_measure(source,source,flow,flow,hidden,hidden,hidden)
    assert mask.all()
    assert np.all(residual==0)
    flow[0]=1
    mask,_,_=temporal_measure(source,source,flow,-flow,hidden,hidden,hidden)
    assert mask[:,:-1].all()
    assert not mask[:,-1].any()
