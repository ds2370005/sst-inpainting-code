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
