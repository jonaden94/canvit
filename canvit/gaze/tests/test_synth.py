"""canvit.gaze.synth: picture lists, splits, the shuffled control, the pool files it writes (CPU, no checkpoint; the
sampling itself is PolicyEpisode.sample, tested in canvit/scanpath/tests)."""

import numpy as np
import pytest
from PIL import Image

from canvit.gaze.data import GazeSet
from canvit.gaze.pool import _write
from canvit.gaze.synth import drop, list_pictures, order_in_split, saccade_stats, shuffle, shuffled, val_pictures


@pytest.fixture()
def synth_pool(tmp_path):
    """A set as ``sample`` writes it: 6 pictures of two sizes, 2 paths of 5 fixations each, 2 val pictures."""
    rng = np.random.default_rng(0)
    pics = tmp_path / "pics"
    pics.mkdir()
    files, hw = [], []
    for i in range(6):
        h, w = (60, 80) if i % 2 else (90, 40)
        files.append(str(pics / f"{i}.png"))
        hw.append((h, w))
        Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8)).save(files[-1])
    hw = np.array(hw, float)
    n = np.repeat(np.arange(6), 2)
    xs = [rng.uniform(0, hw[i, 1], 5) for i in n]
    ys = [rng.uniform(0, hw[i, 0], 5) for i in n]
    split = np.where(val_pictures(6, 2, 0), 1, 0)
    order = order_in_split(split, 0)
    _write(tmp_path / "pool" / "SYN", files,
           {"xs": xs, "ys": ys, "n": n.tolist(), "subject": [0, 1] * 6},
           {"picture": n.tolist(), "split": split[n].tolist(), "order": order[n].tolist()})
    return tmp_path, files, hw, n, xs, ys, split


def test_list_pictures_exclude_and_limit(synth_pool):
    tmp, files, *_ = synth_pool
    (tmp / "pics" / "notes.txt").write_text("not a picture")
    excl = tmp / "exclude.txt"
    excl.write_text(files[2] + "\n" + files[4] + "\n")
    assert list_pictures(tmp / "pics") == files
    assert list_pictures(tmp / "pics", excl) == [f for i, f in enumerate(files) if i not in (2, 4)]
    assert list_pictures(tmp / "pics", excl, limit=2) == files[:2]


def test_splits_and_order():
    v = val_pictures(100, 7, 3)
    assert v.sum() == 7 and (v == val_pictures(100, 7, 3)).all()
    split = np.where(v, 1, 0)
    order = order_in_split(split, 0)
    for s in (0, 1):
        o = np.sort(order[split == s])
        assert np.allclose(o, (np.arange(len(o)) + 0.5) / len(o))


def test_written_set_reads_back(synth_pool):
    """What ``sample`` writes is a pool set the gaze task reads: positions, pictures, splits unchanged."""
    tmp, files, hw, n, xs, ys, split = synth_pool
    s = GazeSet(tmp / "pool", "SYN")
    assert len(s.split) == len(n)
    assert (s.picture == n).all() and (s.split == split[n]).all()
    for i in range(len(n)):
        assert np.allclose(s.xy(i, 16), np.stack([xs[i], ys[i]], -1))
        assert s.size(i) == tuple(int(v) for v in hw[n[i]])
    assert len(s.indices("val")) == 4 and len(s.indices("train")) == 8


def test_shuffled_moves_every_path_within_its_split():
    hw = np.array([[60, 80], [90, 40], [60, 80], [50, 50], [30, 70]], float)
    n = np.repeat(np.arange(5), 3)
    split = np.where(n < 3, 0, 1)
    rng = np.random.default_rng(1)
    xs = [rng.uniform(0, hw[i, 1], 4) for i in n]
    ys = [rng.uniform(0, hw[i, 0], 4) for i in n]
    nx, ny, new_n = shuffled(xs, ys, n, split, hw, seed=0)
    assert (new_n != n).all()
    assert (split == np.where(new_n < 3, 0, 1)).all()
    for i in range(len(n)):  # relative position kept
        assert np.allclose(nx[i] / hw[new_n[i], 1], xs[i] / hw[n[i], 1])
        assert np.allclose(ny[i] / hw[new_n[i], 0], ys[i] / hw[n[i], 0])
    assert len(set(new_n[n == 0])) == 1  # one picture's paths go to one picture (a permutation of pictures)


def test_shuffle_writes_a_readable_set(synth_pool):
    tmp, files, hw, n, xs, ys, split = synth_pool
    shuffle(str(tmp / "pool"), "SYN", "SHUF", seed=0)
    s = GazeSet(tmp / "pool", "SHUF")
    assert (s.picture != n).all() and (s.split == split[n]).all()
    for i in range(len(n)):
        rel_old = np.stack([xs[i] / hw[n[i], 1], ys[i] / hw[n[i], 0]], -1)
        h, w = s.size(i)
        assert np.allclose(s.xy(i, 16) / (w, h), rel_old)


def test_saccade_stats_by_hand():
    hw = np.array([[100, 200]], float)
    # centre, then right by a quarter width, back, and so on: amplitude .25, a 2-cycle at the end
    x = np.array([[100, 150, 100, 150, 100, 150]], float)
    y = np.full_like(x, 50)
    st = saccade_stats(x, y, hw)
    assert st["amplitude"] == 0.25
    assert st["distance_from_centre"] == round((0.25 + 0 + 0.25 + 0 + 0.25) / 5, 3)
    assert st["revisit_5_15_percent"] == 100.0  # fixation 5 (index 5) is in a visited cell
    assert st["ends_in_cycle_percent"] == 100.0


def test_drop_removes_every_path_of_a_listed_picture_and_nothing_else(synth_pool):
    tmp, files, hw, n, xs, ys, split = synth_pool
    (tmp / "names.txt").write_text("pics/3.png\n")
    drop(str(tmp / "pool"), "SYN", str(tmp / "out"), "SYN", str(tmp / "names.txt"))
    s = GazeSet(tmp / "out", "SYN")
    keep = n != 3
    assert (s.picture == n[keep]).all() and (s.split == split[n][keep]).all()
    assert len(s.stimuli) == 6  # stimuli unchanged, so picture indices still match
    for k, i in enumerate(np.flatnonzero(keep)):
        np.testing.assert_allclose(s.xy(k, 5), np.stack([xs[i], ys[i]], -1))
    (tmp / "bad.txt").write_text("pics/9.png\n")
    with pytest.raises(SystemExit):
        drop(str(tmp / "pool"), "SYN", str(tmp / "out2"), "SYN", str(tmp / "bad.txt"))
