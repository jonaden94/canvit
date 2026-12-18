"""Synthetic checks of canvit.scanpath.compare (row 42 acceptance check 4): a map peaked at the fixation, a uniform map,
a shifted map; plus the pieces whose bugs would not show in a summary number."""
import numpy as np
import pandas as pd
import pytest

from canvit.scanpath import compare as C

W, H = C.IMAGE_SIZE


def _peak_map(xy, shape=(20, 32), shift_cells=(0, 0)):
    m = np.zeros(shape)
    r = min(int(xy[1] * shape[0]) + shift_cells[0], shape[0] - 1)
    c = min(int(xy[0] * shape[1]) + shift_cells[1], shape[1] - 1)
    m[r, c] = 1.0
    return m


def test_peaked_uniform_shifted_auc():
    rng = np.random.default_rng(0)
    xy = rng.uniform(0.1, 0.9, size=(12, 2))
    pic = np.arange(12).astype(str)
    peaked = np.stack([_peak_map(p) for p in xy])
    shifted = np.stack([_peak_map(p, shift_cells=(0, 4)) for p in xy])
    uniform = np.ones((12, 20, 32))
    a_peak = C.full_resolution_metrics(peaked, xy, pic)[:, 0]
    a_shift = C.full_resolution_metrics(shifted, xy, pic)[:, 0]
    a_unif = C.full_resolution_metrics(uniform, xy, pic)
    assert (a_peak > 0.99).all()
    assert (a_shift < a_peak - 0.1).all()
    assert np.allclose(a_unif[:, 0], 0.5) and np.allclose(a_unif[:, 1], 0.5)  # all ties
    assert np.allclose(a_unif[:, 2], 0.0)  # NSS of a constant map


def test_uniform_map_has_zero_uncalibrated_information():
    m = np.ones((5, 40, 64))
    for kind in ("prob", "logit"):
        lp = C.uncalibrated_log_probs(m, kind)
        rc = np.array([[3, 7]] * 5)
        assert np.allclose((C.at_cells(lp, rc) + np.log(40 * 64)) / np.log(2), 0.0)
    assert C.uncalibrated_log_probs(m, "score") is None


def test_centred_upsampling_keeps_the_cell_centre():
    m = np.zeros((20, 32))
    m[2, 2] = 1.0  # cell centre at (131.25, 131.25) px
    full = C.upsample(m, centred=True)
    r, c = np.unravel_index(full.argmax(), full.shape)
    assert abs(c + 0.5 - 131.25) <= 1 and abs(r + 0.5 - 131.25) <= 1
    full_h = C.upsample(m, centred=False)  # Haoze's zoom aligns the outer cells: the peak moves outward
    r, c = np.unravel_index(full_h.argmax(), full_h.shape)
    assert c + 0.5 < 131.25 - 15 and r + 0.5 < 131.25 - 15


def test_resize_shrink_is_area_average_and_keeps_mass():
    m = np.random.default_rng(1).random((3, 80, 128))
    s = C.resize(m, (40, 64))
    assert np.allclose(s.sum((1, 2)) * 4, m.sum((1, 2)))


def test_own_max_input_scales_exactly_with_w():
    s = np.random.default_rng(2).normal(size=(4, 20, 32))
    x1, x4 = C.calibration_input(s, "logit"), C.calibration_input(4 * s, "logit")
    assert np.allclose(x4, 4 * x1)
    assert np.allclose(x1.max((1, 2)), 0)
    p = np.exp(s) / np.exp(s).sum((1, 2), keepdims=True)
    assert np.allclose(C.calibration_input(p, "prob"), x1)  # a density gives the same input as its logits


def test_ban_floor_puts_banned_cells_at_the_bottom():
    noban = C.calibration_input(np.log(np.random.default_rng(3).random((3, 4, 4))), "logit")
    ban = noban.copy()
    ban[:, 0, 0] = -np.inf
    f = C.ban_floor(noban)
    x = np.maximum(np.where(np.isfinite(ban), ban, -np.inf), f)
    assert np.isfinite(x).all() and np.allclose(x[:, 0, 0], f) and f == noban.min()


def test_centre_bias_leaves_the_picture_out():
    people = {("a", "p1.jpg"): {"xy": [np.array([[.5, .5], [.1, .1]])], "subject": [0], "bbox": np.zeros(4),
                                "correct": [1]},
              ("a", "p2.jpg"): {"xy": [np.array([[.5, .5], [.9, .9]])], "subject": [0], "bbox": np.zeros(4),
                                "correct": [1]}}
    cb = C.centre_bias_loo(people, (40, 64))
    r1, c1 = np.unravel_index(cb["p1.jpg"].argmax(), (40, 64))
    assert (r1, c1) == (36, 57)  # p1 is predicted by p2's fixation only (0.9, 0.9)
    assert np.isclose(cb["p1.jpg"].sum(), 1)


def test_scanpath_rows_cut_and_hit_rules():
    box = np.array([800.0, 500.0, 80.0, 50.0])  # centre (840, 525)
    xy = np.array([[840, 525], [100, 100], [841, 526]]) / np.array([W, H])  # starts ON the target
    rows = pd.DataFrame(C.scanpath_rows(xy, box, 3), columns=C.B_COLUMNS)
    assert rows.hit_point.tolist() == [False, True, False]
    assert rows.before_point.tolist() == [True, True, False]  # t=3 does not exist
    assert not rows.exists[2]
    assert np.isclose(rows.sacc_len_deg[0], np.hypot(740, 425) / C.PPD)
    assert np.isclose(rows.dist_before_deg[1], np.hypot(740, 425) / C.PPD)
    assert np.isclose(rows.cos_to_target[1], 1.0, atol=1e-3)


def test_test_b_from_sampled_npz_records(tmp_path):
    xy = np.array([[[.5, .5], [.1, .1], [.9, .9]], [[.5, .5], [.2, .2], [-1, -1]]], np.float32)  # 2 rollouts
    np.savez(tmp_path / "s.npz", scanpath_xy=np.stack([xy, xy]), bbox=np.array([[0, 0, 300, 200], [0, 0, 1, 1.]]),
             task=np.array(["cup", "cup"]), name=np.array(["a.jpg", "b.jpg"]), condition=np.array(["TP", "TA"]))
    m = {"name": "m", "variant": "sampled", "records": C.sampled_records(str(tmp_path / "s.npz"), "TP")}
    df = C.test_b([m], None, "TP", n_sacc=2)
    assert len(df) == 4 and set(df.picture) == {"a.jpg"} and (df.model == "m").all()
    assert df[df.rollout == 0].hit_point.tolist() == [True, False]  # (168, 105) is in the box, (1512, 945) not
    assert df[df.rollout == 1].exists.tolist() == [True, False]  # the -1 padding ends the path


def test_picture_folds_fixed_and_shared():
    f1 = C.picture_folds(["b", "a", "c", "a"])
    f2 = C.picture_folds(["c", "b", "a"])
    assert f1 == f2 and set(f1.values()) <= set(range(C.FOLDS))


def test_bootstrap_paired_difference_of_identical_rows_is_zero():
    rng = np.random.default_rng(4)
    base = pd.DataFrame({"picture": np.repeat(list("abcdef"), 3), "target": "t", "condition": "TP",
                         "AUC": rng.random(18)})
    df = pd.concat([base.assign(model="m1", variant="noban"), base.assign(model="m2", variant="noban")])
    b = C.bootstrap(df, "AUC", ref=("m1", "noban"), n=200)
    r = b[b.model == "m2"].iloc[0]
    assert r["diff"] == pytest.approx(0) and r.diff_lo == pytest.approx(0) and r.diff_hi == pytest.approx(0)


def test_predicted_lengths_top_and_expected():
    m = np.full((1, 20, 32), -10.0)
    m[0, 10, 20] = 10.0  # cell centre (1076.25, 551.25) px
    prev = np.array([[26.25 / W, 551.25 / H]])  # (26.25, 551.25) px: same row
    top, exp = C.predicted_lengths(m, "logit", prev)
    assert np.isclose(top[0], (1076.25 - 26.25) / C.PPD)
    assert np.isclose(exp[0], top[0], rtol=1e-3)  # almost all mass on the top cell
    assert np.isnan(C.predicted_lengths(np.abs(m), "score", prev)[1][0])


def test_map_peak_hits_negative_map():
    m = np.full((20, 32), -5.0)
    m[10, 16] = -1.0  # centre (866.25, 551.25) px
    assert C.map_peak_hits(m, np.array([840.0, 520.0, 60.0, 60.0])) == (True, True)
    assert C.map_peak_hits(m, np.array([100.0, 100.0, 50.0, 50.0])) == (False, False)


def test_auc_density_equals_auc_for_a_density():
    # rising left to right: linear (raw) and log (density) upsampling order the pixels the same way
    rng = np.random.default_rng(1)
    d = np.broadcast_to(np.exp(np.linspace(0, 3, 32))[None, None], (3, 20, 32)).copy()
    d /= d.sum((1, 2), keepdims=True)
    xy = rng.random((3, 2))
    fr = C.full_resolution_metrics(d, xy, np.array(["a", "b", "c"]), logp=np.log(d))
    assert np.allclose(fr[:, 4], fr[:, 0], atol=1e-6)


def test_rank_fix_ignores_any_global_monotone_change():
    rng = np.random.default_rng(4)
    x = rng.random((12, 5, 8)) + 0.01
    rc = np.stack([rng.integers(0, 5, 12), rng.integers(0, 8, 12)], 1)
    a = C.rank_fix(x[:8], rc[:8], x)
    for g in (np.log, np.sqrt, lambda v: v ** 3):
        assert np.array_equal(a, C.rank_fix(g(x[:8]), rc[:8], g(x)))
    assert a.min() >= 0 and a.max() <= 1
    b = C.rank_fix(x[:8], rc[:8], x, n_points=40)  # the curve-size test (row 42, 2026-12-18)
    assert np.array_equal(b, C.rank_fix(np.log(x[:8]), rc[:8], np.log(x), n_points=40))
    assert b.min() >= 0 and b.max() <= 1


def _people_and_records(tmp_path, n_pic=10, h=5, w=8):
    """Synthetic conditional records (Haoze's fields) whose map is peaked at the next fixation, plus the people."""
    rng = np.random.default_rng(5)
    people = {}
    for i in range(n_pic):
        key = ("cup", f"{i:03d}.jpg")
        xy = [rng.random((4, 2)).astype(np.float32) * 0.9 + 0.05 for _ in range(2)]
        people[key] = {"xy": xy, "subject": [1, 2], "bbox": np.array([100., 100., 50., 50.]), "correct": [1, 1]}
        hxy = np.stack(xy)
        hm = np.full((2, 4, h, w), -3.0, np.float32)
        px = C._pixels(hxy.reshape(-1, 2), (w, h)).reshape(2, 4, 2)
        for s in range(2):
            for k in range(4):
                hm[s, k, px[s, k, 1], px[s, k, 0]] = 3.0
        np.savez(tmp_path / f"cup_{i:03d}.npz", human_xy=hxy, heatmaps=hm, subject_ids=np.array([1, 2]),
                 bbox=np.array([100., 100., 50., 50.]), image_path=np.array(f"/x/{i:03d}.jpg"),
                 target_category=np.array("cup"))
    return people


def test_ban_at_scoring_bans_the_earlier_fixation_cells(tmp_path):
    people = _people_and_records(tmp_path)
    df, maps = C.flatten_conditional(tmp_path, people)
    banned, kind = C.ban_at_scoring(maps, "logit", df, people, low=-9.0)
    assert kind == "prob" and np.allclose(banned.sum((1, 2)), 1)
    i = int(np.flatnonzero(df.k.to_numpy() == 3)[0])
    t = people[(df.target[i], df.picture[i])]
    prev = C._pixels(t["xy"][int(df.person_idx[i])][:3], (8, 5))
    assert np.all(banned[i, prev[:, 1], prev[:, 0]] < 1e-11)
    s, _ = C.ban_at_scoring(maps, "score", df, people, low=-9.0)
    assert np.all(s[i, prev[:, 1], prev[:, 0]] == -9.0)


def test_test_a_end_to_end_plumbing(tmp_path):
    """Both forms, both variants (the ban made at scoring), columns present and finite; with a stand-in calibrator
    (the input normalised as a density) the peaked maps beat the centre bias."""
    people = _people_and_records(tmp_path)

    def fit_stub(x_fit, rc_fit, group_fit, x_score):
        x = np.asarray(x_score, np.float64) + 1e-6
        return np.log(x / x.sum((1, 2), keepdims=True))

    models = [{"name": "m", "variant": "noban", "kind": "logit", "src": tmp_path},
              {"name": "m", "variant": "ban", "kind": "logit", "src": tmp_path, "ban_at_scoring": True}]
    df = C.test_a(models, people, "TP", fit_fn=fit_stub, grids=((5, 8),), procs=1)
    assert len(df) == 2 * 10 * 2 * 3
    for col in ("LL_cal_std", "IG_cal_std", "NSS_cal_std", "AUC_density_std", "LL_cal_rankfix", "IG_cal_rankfix"):
        assert np.isfinite(df[col]).all(), col
    nb = df[df.variant == "noban"]
    assert nb.IG_cal_std.mean() > 0 and np.isfinite(nb.IG_uncal).all()
    assert df[df.variant == "ban"].IG_uncal.isna().all()
    assert (df.fit_status_std == -1).all() and (df.fit_nit_rankfix == -1).all()  # the stub reports no info
    assert df.fit_loss_std.isna().all()


def test_fit_ours_reports_its_status_and_takes_a_random_start():
    """Default unchanged by return_info; SLSQP's status 9 at the iteration cap; a random start is reproducible and
    starts elsewhere (2026-12-17, convergence check)."""
    rng = np.random.default_rng(3)
    x = rng.random((60, 6, 8)).astype(np.float32)
    rc = np.stack([rng.integers(0, 6, 60), rng.integers(0, 8, 60)], 1)
    g = np.arange(60) // 4
    plain = C.fit_ours(x, rc, g, x[:5])
    lp, info = C.fit_ours(x, rc, g, x[:5], return_info=True)
    assert np.array_equal(plain, lp) and {"nit", "status", "success", "fun", "message"} <= set(info)
    _, cut = C.fit_ours(x, rc, g, x[:5], maxiter=3, return_info=True)
    assert cut["status"] == 9 and cut["nit"] == 3
    a = C.fit_ours(x, rc, g, x[:5], maxiter=3, init_seed=1)
    assert np.array_equal(a, C.fit_ours(x, rc, g, x[:5], maxiter=3, init_seed=1))
    assert not np.allclose(a, C.fit_ours(x, rc, g, x[:5], maxiter=3))


def test_calibrate_many_reads_old_stores_and_reports_fit_info(tmp_path):
    import pickle
    x = np.ones((10, 3, 4), np.float32)
    fold = np.arange(10) % 5
    lp = np.full((2, 3, 4), -np.log(12), np.float32)
    with open(tmp_path / "s.pkl", "wb") as fh:  # a store written before fit_info existed: 4-tuples
        for f in range(5):
            pickle.dump(("m", f, fold == f, lp), fh)

    def fit_info(x_fit, rc_fit, g, x_score):
        return np.log(x_score / x_score.sum((1, 2), keepdims=True)), {"nit": 7, "status": 0}

    inp = {"m": dict(x=x, rc=np.zeros((10, 2), int), group=np.arange(10), fold=fold, form="std", fit_fn=fit_info),
           "n": dict(x=x, rc=np.zeros((10, 2), int), group=np.arange(10), fold=fold, form="std", fit_fn=fit_info)}
    infos = {}
    out = C.calibrate_many(inp, procs=1, store=str(tmp_path / "s.pkl"), infos=infos)
    assert np.isfinite(out["m"]).all() and np.isfinite(out["n"]).all()
    assert infos[("m", 0)] is None and infos[("n", 3)] == {"nit": 7, "status": 0}


def test_fit_subsets_same_rows_whatever_the_order():
    rng = np.random.default_rng(6)
    n = 400
    df = pd.DataFrame({"target": "cup", "picture": [f"{i % 40:03d}.jpg" for i in range(n)],
                       "person_idx": rng.integers(0, 10, n), "k": np.arange(n)})
    df["fold"] = df.picture.str[:3].astype(int) % 5
    a = C.fit_subsets(df, 100)
    perm = rng.permutation(n)
    b = C.fit_subsets(df.iloc[perm].reset_index(drop=True), 100)
    for f in range(5):
        assert a[f].sum() == 100 and not (a[f] & (df.fold.to_numpy() == f)).any()
        assert np.array_equal(a[f][perm], b[f])
        assert df[a[f]].picture.nunique() == 32  # every training picture gets its share
    assert not np.array_equal(a[0], C.fit_subsets(df, 100, seed=1)[0])


def test_calibrate_many_resumes_from_its_store(tmp_path):
    rng = np.random.default_rng(7)
    x = rng.random((20, 3, 4)).astype(np.float32)
    rc = np.zeros((20, 2), int)
    fold = np.arange(20) % 5

    def fit_a(x_fit, rc_fit, g, x_score):
        return np.log(x_score / x_score.sum((1, 2), keepdims=True))

    def fit_fail(*a):
        raise AssertionError("refitted a stored fit")

    inp = {"m": dict(x=x, rc=rc, group=np.arange(20), fold=fold, form="std", fit_fn=fit_a)}
    first = C.calibrate_many(inp, procs=1, store=str(tmp_path / "s.pkl"))
    inp["m"]["fit_fn"] = fit_fail
    again = C.calibrate_many(inp, procs=1, store=str(tmp_path / "s.pkl"))
    assert np.array_equal(first["m"], again["m"]) and np.isfinite(again["m"]).all()
