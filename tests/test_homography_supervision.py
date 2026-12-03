import numpy as np
import pytest
import torch

from scripts.match_pairs import sample_homography
from src.config.default import get_cfg_defaults
from src.loftr.utils.geometry import warp_kpts_homography
from src.loftr.utils.supervision import spvs_coarse, spvs_fine

H_IMG, W_IMG = 480, 640
C, WIN = 8, 8  # coarse stride, fine window
WC = W_IMG // C


def config():
    cfg = get_cfg_defaults()
    cfg.LOFTR.LOSS.COARSE_OVERLAP_WEIGHT = True
    cfg.LOFTR.LOSS.FINE_OVERLAP_WEIGHT = True
    return cfg


def translation(tx, ty):
    return np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1]], dtype=np.float64)


def coarse_gt(H, h=H_IMG, w=W_IMG, scale=None):
    data = {
        'image0': torch.zeros(1, 1, h, w), 'image1': torch.zeros(1, 1, h, w),
        'H_0to1': torch.tensor(H, dtype=torch.float32)[None],
        'pair_names': [('rgb', 'thermal')],
    }
    if scale is not None:
        data['scale0'] = data['scale1'] = torch.tensor([scale], dtype=torch.float32)
    spvs_coarse(data, config())
    return data


def cell_xy(idx, wc=WC):
    idx = np.asarray(idx)
    return np.stack([idx % wc, idx // wc], -1).astype(np.float64) * C


def apply_h(H, pts):
    p = np.concatenate([pts, np.ones((len(pts), 1))], 1) @ H.T
    return p[:, :2] / p[:, 2:]


def test_translation_maps_cell_to_expected_index():
    data = coarse_gt(translation(21, 5))
    i = 5 * WC + 10
    j = data['spv_j_ids'][data['spv_i_ids'] == i]
    assert j.tolist() == [493]
    assert data['conf_matrix_gt'][0, i, 493] == 1
    assert data['conf_matrix_gt'][0, i].sum() == 1


def test_identity_matches_every_cell_to_itself():
    data = coarse_gt(np.eye(3))
    i, j = data['spv_i_ids'], data['spv_j_ids']
    assert torch.equal(i, j)
    assert len(i) == (H_IMG // C) * WC - 1  # cell 0 is always ignored


def test_random_perspective_gt_is_within_half_a_cell_and_mutual():
    H = sample_homography(np.random.default_rng(0), W_IMG, H_IMG)
    data = coarse_gt(H)
    i, j = data['spv_i_ids'].numpy(), data['spv_j_ids'].numpy()
    assert len(i) > 0.5 * (H_IMG // C) * WC

    err = np.abs(apply_h(H, cell_xy(i)) - cell_xy(j))
    assert err.max() <= C / 2 + 1e-3

    back = np.round(apply_h(np.linalg.inv(H), cell_xy(j)) / C).astype(int)
    assert np.array_equal(back[:, 0] + back[:, 1] * WC, i)


def test_scale_is_respected():
    # 320x240 input resized from 640x480; H is in original pixels.
    scaled = coarse_gt(translation(42, 10), h=240, w=320, scale=[2.0, 2.0])
    i = 5 * 40 + 10
    assert scaled['spv_j_ids'][scaled['spv_i_ids'] == i].tolist() == [6 * 40 + 13]

    plain = coarse_gt(translation(21, 5), h=240, w=320)
    assert len(plain['spv_i_ids']) > 900
    assert torch.equal(scaled['spv_i_ids'], plain['spv_i_ids'])
    assert torch.equal(scaled['spv_j_ids'], plain['spv_j_ids'])


def test_cells_warped_outside_image1_are_not_gt():
    # x = -3 still rounds to coarse column 0 and passes the mutual check.
    data = coarse_gt(translation(-3, 0))
    cols = data['spv_i_ids'] % WC
    assert len(cols) > 4000
    assert not (cols == 0).any()


def test_mask_is_inside_image1_borders_included():
    pts = torch.tensor([[[0., 0.], [618., 474.], [619., 474.], [-22., 0.], [-21., -5.]]])
    valid, warped = warp_kpts_homography(pts, torch.tensor(translation(21, 5), dtype=torch.float32)[None],
                                         H_IMG, W_IMG)
    assert valid.tolist() == [[True, True, False, False, True]]
    assert torch.allclose(warped, pts + torch.tensor([21., 5.]))


# The negative shift puts fine-window pixels left of / above image1, where only the mask rejects them.
@pytest.mark.parametrize('tx, ty', [(21, 5), (21.3, 5.6), (-21.3, -5.6)])
def test_fine_gt_matches_analytic_offset(tx, ty):
    cfg = config()
    data = coarse_gt(translation(tx, ty), scale=[1.0, 1.0])  # spvs_fine needs scale0/scale1
    data.update({'b_ids': data['spv_b_ids'], 'i_ids': data['spv_i_ids'], 'j_ids': data['spv_j_ids'],
                 'hw0_f': [H_IMG, W_IMG], 'hw1_f': [H_IMG, W_IMG]})
    i_c, j_c = data['i_ids'].numpy(), data['j_ids'].numpy()
    spvs_fine(data, cfg)

    # Fine window of coarse cell c: pixels at C*c + k - 3.5, k = 0..7 (stride 1).
    k = np.arange(WIN * WIN)
    offset = np.stack([k % WIN, k // WIN], -1) - WIN // 2 + 0.5
    pt0 = cell_xy(i_c)[:, None] + offset[None]
    delta = pt0 + [tx, ty] - cell_xy(j_c)[:, None] + WIN // 2 - 0.5
    rounded = np.round(delta)
    inside = (pt0 + [tx, ty] >= 0).all(-1) & (pt0[..., 0] + tx <= W_IMG - 1) & (pt0[..., 1] + ty <= H_IMG - 1)
    expected = inside & ((rounded >= 0) & (rounded < WIN)).all(-1)

    assert expected.sum() > 1000
    m, i_f = data['m_ids_f'].numpy(), data['i_ids_f'].numpy()
    got = np.zeros_like(expected)
    got[m, i_f] = True
    assert np.array_equal(got, expected)
    assert np.array_equal(data['j_ids_f_dj'].numpy(), rounded[m, i_f, 0])
    assert np.array_equal(data['j_ids_f_di'].numpy(), rounded[m, i_f, 1])
    analytic = (delta - rounded)[m, i_f]
    assert np.allclose(data['expec_f_gt'].numpy(), analytic, atol=1e-4)
    assert np.allclose(analytic, [tx - round(tx), ty - round(ty)], atol=1e-6)
