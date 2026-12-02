"""The COCO-Search18 adapter (dedup, letterbox, augmentation + target retention) and the
search targets / loss / hit metric."""

import math

import pytest
import torch

from canvit.search.config import SearchAugConfig
from canvit.search.data import (
    SearchDataset,
    box_inside_fraction,
    coco_search18_classes,
    collate_search,
    letterbox_hw,
    load_coco_search18,
)
from canvit.search.loss import (
    argmax_centres,
    cell_overlaps_box,
    inside_box,
    per_image_loss,
    percent_label,
    square_overlaps_box,
    target_map,
)

S = 512


def _records(root, part="train"):
    classes = coco_search18_classes(root)
    return load_coco_search18(root, split=1, part=part, classes=classes), classes


# --------------------------------------------------------------------------- #
# adapter
# --------------------------------------------------------------------------- #
def test_records_are_deduplicated_per_image_and_target(fake_cs18):
    root, pairs = fake_cs18
    recs, classes = _records(root)
    assert len(recs) == len(pairs["train"])  # 3 subjects per pair -> one record
    assert classes == sorted(classes) and len(classes) == 18


def test_conflicting_boxes_are_refused(fake_cs18, tmp_path):
    import json
    import shutil
    root, _ = fake_cs18
    bad = tmp_path / "cs18"
    shutil.copytree(root, bad)
    path = bad / "fixations" / "coco_search18_fixations_TP_train_split1.json"
    recs = json.loads(path.read_text())
    recs[1]["bbox"] = [1.0, 2.0, 3.0, 4.0]  # subject 2 of pair 0 disagrees
    path.write_text(json.dumps(recs))
    with pytest.raises(ValueError, match="two different target boxes"):
        _records(bad)


def test_letterbox_maps_the_box_exactly(fake_cs18):
    root, pairs = fake_cs18
    recs, _ = _records(root, "valid")
    ds = SearchDataset(recs, scene_size=S, aug=None)
    ch, cw = letterbox_hw(1050, 1680, S)
    assert (ch, cw) == (320, 512)
    for i, rec in enumerate(recs):
        s = ds[i]
        assert s["image"].shape == (3, S, S)
        x, y, w, h = rec.bbox_xywh
        top = (S - ch) / 2
        sc = S / 1680
        want = torch.tensor([x * sc, y * sc + top, (x + w) * sc, (y + h) * sc + top]) / S * 2 - 1
        assert torch.allclose(s["boxes"][0], want, atol=2e-3), (s["boxes"][0], want)
        # the letterbox bands are black (= -mean/std after normalisation)
        assert torch.allclose(s["image"][:, 0, :], s["image"][:, 0, :1].expand(-1, S))


def test_aug_defaults_per_dataset():
    from canvit.search.config import resolve_aug
    from canvit.search.release import ReleaseDataset
    c = resolve_aug(SearchAugConfig(), "coco_search18")
    assert (c.crop_scale, c.color_jitter, c.jitter, c.grayscale_p) == ((0.6, 1.0), False, (0.4, 0.4, 0.4, 0.1), 0.1)
    r = resolve_aug(SearchAugConfig(), "release")
    assert (r.crop_scale, r.color_jitter, r.jitter, r.grayscale_p) == ((0.9, 1.0), True, (0.4, 0.4, 0.4, 0.0), 0.0)
    u = resolve_aug(SearchAugConfig(crop_scale=(0.8, 1.0), color_jitter=False), "release")  # the user's values win
    assert (u.crop_scale, u.color_jitter, u.jitter) == ((0.8, 1.0), False, (0.4, 0.4, 0.4, 0.0))
    assert SearchDataset([], scene_size=S, aug=SearchAugConfig()).aug == c
    assert ReleaseDataset.DATASET == "release"


@pytest.mark.parametrize("aug", [
    SearchAugConfig(),
    SearchAugConfig(rotate=True, affine=True, color_jitter=True, autocontrast=True),
])
def test_augmentation_always_keeps_the_target(fake_cs18, aug):
    root, _ = fake_cs18
    recs, _ = _records(root)
    ds = SearchDataset(recs, scene_size=S, aug=aug)
    torch.manual_seed(0)
    ch, cw = letterbox_hw(1050, 1680, S)
    top = (S - ch) / 2
    for _ in range(3):
        for i in range(len(ds)):
            b = ds[i]["boxes"][0]
            assert torch.all(b[2:] > b[:2]), "the target box must not collapse"
            # inside the letterboxed content band
            assert b[1] >= (top / S * 2 - 1) - 1e-4 and b[3] <= ((top + ch) / S * 2 - 1) + 1e-4
            assert b[0] >= -1 - 1e-4 and b[2] <= 1 + 1e-4


def test_box_inside_fraction():
    boxes = torch.tensor([[0., 0., 10., 10.], [-5., 0., 5., 10.], [20., 20., 30., 30.]])
    assert torch.allclose(box_inside_fraction(boxes, (15, 15)), torch.tensor([1.0, 0.5, 0.0]))


def test_collate_pads_boxes_with_nan():
    a = {"image": torch.zeros(3, 4, 4), "target": torch.tensor(1), "boxes": torch.zeros(1, 4),
         "present": torch.tensor(True)}
    b = {"image": torch.zeros(3, 4, 4), "target": torch.tensor(2), "boxes": torch.ones(2, 4),
         "present": torch.tensor(True)}
    out = collate_search([a, b])
    assert out["boxes"].shape == (2, 2, 4) and torch.isnan(out["boxes"][0, 1]).all()
    # an all-absent batch still has one (NaN) box row per sample
    c = {"image": torch.zeros(3, 4, 4), "target": torch.tensor(0), "boxes": torch.zeros(0, 4),
         "present": torch.tensor(False)}
    out = collate_search([c, c])
    assert out["boxes"].shape == (2, 1, 4) and torch.isnan(out["boxes"]).all()
    assert out["present"].tolist() == [False, False]


# --------------------------------------------------------------------------- #
# targets / loss / hit
# --------------------------------------------------------------------------- #
G = 32


def _box(cx, cy, half=0.05):
    return torch.tensor([[[cx - half, cy - half, cx + half, cy + half]]])


def test_target_maps_are_distributions():
    boxes = torch.cat([_box(0.1, -0.3), _box(-0.6, 0.7)])
    for kind in ("kl_gaussian", "nll_point"):
        t = target_map(boxes, grid=G, kind=kind, sigma=2.5 / 64)
        assert t.shape == (2, G * G)
        assert torch.allclose(t.sum(-1), torch.ones(2))


def test_gaussian_peaks_at_the_box_centre_cell():
    t = target_map(_box(0.1, -0.3), grid=G, kind="kl_gaussian", sigma=2.5 / 64)
    idx = t.argmax(-1).item()
    iy, ix = divmod(idx, G)
    assert ix == math.floor((0.1 + 1) / 2 * G) and iy == math.floor((-0.3 + 1) / 2 * G)


def test_nll_point_is_the_small_sigma_limit_of_kl_gaussian():
    boxes = _box(0.13, -0.27)
    logits = torch.randn(1, G, G)
    nll = per_image_loss(logits, target_map(boxes, grid=G, kind="nll_point", sigma=0.0))
    kl = per_image_loss(logits, target_map(boxes, grid=G, kind="kl_gaussian", sigma=1e-4))
    assert torch.allclose(nll, kl, atol=1e-4)
    # and NLL is exactly -log p(cell)
    ix, iy = math.floor((0.13 + 1) / 2 * G), math.floor((-0.27 + 1) / 2 * G)
    assert torch.allclose(nll, -torch.log_softmax(logits.flatten(1), -1)[:, iy * G + ix])


def test_multiple_boxes_share_the_mass():
    boxes = torch.cat([_box(0.5, 0.5), _box(-0.5, -0.5)], dim=1)  # one sample, two boxes
    t = target_map(boxes, grid=G, kind="nll_point", sigma=0.0)
    assert (t > 0).sum() == 2 and torch.allclose(t[t > 0], torch.tensor([0.5, 0.5]))


def test_cell_criterion_on_small_boxes():
    """``cell_overlaps_box``: the canvas cell containing the point overlaps the box with positive area. A box
    smaller than a cell and between cell centres (strictly unfindable) is found from anywhere in its cell."""
    g = 32  # cells of 2/32 = 0.0625 in [-1, 1] units; cell 16 spans [0, 0.0625], centre 0.03125
    small = torch.tensor([[[0.01, 0.01, 0.02, 0.02]]])
    pt = lambda x, y: torch.tensor([[x, y]])  # noqa: E731
    centre = pt(0.03125, 0.03125)
    assert not inside_box(centre, small).item()  # the strict criterion misses it at its own cell's centre
    assert cell_overlaps_box(centre, small, grid=g).item()
    assert cell_overlaps_box(pt(0.06, 0.001), small, grid=g).item()  # any point of that cell
    assert not cell_overlaps_box(pt(0.07, 0.03), small, grid=g).item()  # the next cell
    edge = torch.tensor([[[0.0625, 0.0, 0.07, 0.03]]])  # starts at cell 16's right edge
    assert not cell_overlaps_box(centre, edge, grid=g).item()  # touching = zero area
    assert cell_overlaps_box(pt(0.07, 0.01), edge, grid=g).item()
    assert cell_overlaps_box(pt(1.0, -1.0), torch.tensor([[[0.97, -1.0, 1.0, -0.99]]]), grid=g).item()  # borders
    absent = torch.full((1, 1, 4), float("nan"))
    assert not cell_overlaps_box(centre, absent, grid=g).item()
    two = torch.tensor([[[0.5, 0.5, 0.6, 0.6], [0.01, 0.01, 0.02, 0.02]]])  # any of several boxes
    assert cell_overlaps_box(centre, two, grid=g).item()


def test_localisation_criteria():
    """``inside_box`` (strict) and ``square_overlaps_box`` (Haoze / GVSM: a square of side
    box_frac x scene around the point overlaps the box with positive area)."""
    box = torch.tensor([[[0.0, 0.0, 0.2, 0.2]]])  # one box, [-1, 1] units
    pt = lambda x, y: torch.tensor([[x, y]])  # noqa: E731
    assert inside_box(pt(0.1, 0.1), box).item() and inside_box(pt(0.2, 0.0), box).item()  # edges count
    assert not inside_box(pt(0.25, 0.1), box).item()
    # square of side 0.1 x scene = half-side 0.1 in [-1, 1] units
    assert square_overlaps_box(pt(0.25, 0.1), box, box_frac=0.1).item()
    assert not square_overlaps_box(pt(0.31, 0.1), box, box_frac=0.1).item()
    assert not square_overlaps_box(pt(0.30, 0.1), box, box_frac=0.1).item()  # touching = zero area
    with pytest.raises(AssertionError, match="inside_box"):
        square_overlaps_box(pt(0.1, 0.1), box, box_frac=0.0)
    assert percent_label(0.1) == "10_percent" and percent_label(0.125) == "12.5_percent"
    # the task head's argmax: the cell centre of the hottest cell
    logits = torch.full((1, G, G), -10.0)
    iy = ix = math.floor((0.1 + 1) / 2 * G)
    logits[0, iy, ix] = 10.0
    c = argmax_centres(logits)
    assert inside_box(c, box).item()
    assert abs(c[0, 0] - 0.1) < 2 / G and abs(c[0, 1] - 0.1) < 2 / G


# --------------------------------------------------------------------------- #
# target-absent trials
# --------------------------------------------------------------------------- #
def test_target_absent_records_and_samples(fake_cs18):
    from canvit.search.config import SearchConfig
    from canvit.search.data import load_records
    root, _ = fake_cs18
    classes = coco_search18_classes(root)
    both = load_records(SearchConfig(data_root=root, condition="both"), "train", classes)
    tp = load_records(SearchConfig(data_root=root, condition="tp"), "train", classes)
    ta = [r for r in both if r.bbox_xywh is None]
    assert len(tp) == 6 and len(ta) == 6 and len(both) == 12  # 3 subjects deduplicated
    assert all(r.path.parent == root / "images" and r.path.name.startswith("ta_") for r in ta)
    assert [r.bbox_xywh is None for r in both[:4]] == [False, True, False, True]  # interleaved
    ds = SearchDataset(ta, scene_size=S, aug=SearchAugConfig(crop=True))
    s = ds[0]
    assert s["present"].item() is False and s["boxes"].shape == (0, 4) and s["image"].shape == (3, S, S)
    with pytest.raises(ValueError, match="split1"):
        load_records(SearchConfig(data_root=root, condition="both", split=2), "train", classes)


def test_target_absent_row_has_zero_target_and_zero_kl():
    boxes = torch.cat([_box(0.2, -0.3), torch.full((1, 1, 4), math.nan)])
    tm = target_map(boxes, grid=G, kind="kl_gaussian", sigma=2.5 / 64)
    assert tm[0].sum().item() == pytest.approx(1.0) and tm[1].abs().sum().item() == 0.0
    kl = per_image_loss(torch.randn(2, G, G), tm)
    assert kl[1].item() == 0.0 and kl[0].item() > 0
    centres = argmax_centres(torch.randn(2, G, G))
    assert not inside_box(centres, boxes)[1] and not square_overlaps_box(centres, boxes, box_frac=0.1)[1]


def test_presence_loss_matches_haozes_two_way_ce_and_focal():
    import torch.nn.functional as F

    from canvit.search.loss import presence_loss
    logit = torch.tensor([2.0, -1.0, 0.3, -0.5])
    present = torch.tensor([True, True, False, False])
    two_way = torch.stack([torch.zeros(4), logit], 1)  # [absent, present] logits, difference = logit
    ce2 = F.cross_entropy(two_way, present.long(), reduction="none")
    assert torch.allclose(presence_loss(logit, present, kind="ce", gamma=2.0), ce2, atol=1e-6)
    pt = torch.exp(-ce2)
    assert torch.allclose(presence_loss(logit, present, kind="focal", gamma=2.0), (1 - pt) ** 2 * ce2, atol=1e-6)


def test_the_original_release_layout_is_refused(tmp_path):
    """Only the restructured layout (flat images/, fixations/) is supported; a root in the
    release's original layout (per-task image folders, JSONs in the root) fails by name."""
    (tmp_path / "images" / "bottle").mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="ORIGINAL release layout"):
        coco_search18_classes(tmp_path)
