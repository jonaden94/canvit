"""VENDORED from get_datasets' reference sampler (``functionality/search_index/sampler.py``) as shipped in the search
releases: ``basic-v1/sampler.py`` (sha256 7054868f2b3f33acaa6e6406fc1cccbcccb75013caec72debe11a8536977eda6,
release commit d0cf175); since 2026-11-27 get_datasets 14c6fc6's = ``basic-v2/sampler.py`` (sha256
ae6c4767aa09f0dca88e70b9f1db01b03ec8053b974b6df9b3bb7444e7285881), which is basic-v1's plus the ``vp_*`` parts
(visual prompts) and ``source_match`` (on from basic-v3; read from the release's meta.json ``sampler_defaults``);
since 2026-12-04 ``basic-v4/sampler.py`` (sha256 f8e76d15286596cbe90900ec614e45a48ae62ef08c0f4ab6cdbf3ff2d10e5c42,
release commit c895521), which adds ``isa.parquet`` to the blocking of implicit negatives (a no-op for releases
without that file, i.e. basic-v1 to basic-v3) and ``min_rel_side`` (default 0 = off).
``basic-v5/sampler.py`` (2026-12-07) is the same file as basic-v4's (same sha256).
``basic-v6/sampler.py`` (2026-12-11, sha256 5d2573df1ebef55df8eebdc6cb8edd8b38467271261eab04ead7fd5b875b356a,
release commit 4cfb8b0) adds ``hard_absent_share`` (default 0 = basic-v5's behaviour, bit for bit).
The releases' spec (README section 4) says: port it as it is. Changes, all marked ``# canvit:``:
- each epoch row also carries ``image_idx`` (the row of ``images.parquet``, as the releases'
  ``reference/epoch_*.parquet`` do): present rows from ``examples.image_idx``, absent rows from
  ``neg_explicit.image_idx`` / ``implicit_images.image_idx``;
- ``visual_prompts`` takes that carried ``image_idx`` instead of looking (source, image) up in a MultiIndex of
  ``images.parquet`` (the same numbers; saves reading 3.2M string pairs).
Nothing else differs, so every random call is the reference's. ``canvit/search/tests/test_release.py`` checks the
reference epochs row for row (``vp_idx`` included on a visual-prompt release). Do not edit the logic here: a new
release brings its own sampler, to be vendored again.

Epoch sampler of the search training set (user decisions 2026-11-23; repo docs/search_dataset.md section 8).
Reads the index of build_index.py; only numpy / pandas, so the canvit loader can use it as it is.

Present trials:
- class: fixed cap K. A class with n examples gets min(n, K) draws per epoch (classes = nodes of the cut; finer
  prompts count under their class).
- position: inside a class, the 9 cells of the box centre as even as possible with at most r draws of one example
  per epoch (water-filling: a cell gets at most r x its examples, the rest goes evenly to the other cells).
- no size weight.
- an example's expected draws w are rounded at random to floor(w) or floor(w) + 1 each epoch (so never more than
  r), then all trials are shuffled.
- prompt: uniform among the example's prompts (its class and qualifying finer prompts); text: original or
  normalised label, 50 / 50.
Absent trials (share `absent` of all trials): prompt and text copied from a random present trial of the epoch whose
prompt has negatives; the image is drawn uniformly from all negatives of that prompt (explicit negatives at the
prompt or above it, implicit negatives of complete sources: no object at, below or above the prompt), never a val
absent trial.
source_match (default off; on from basic-v3, owner 2026-11-26): the absent picture comes from the SAME source as its
donor present trial wherever the prompt has negatives from that source (explicit negatives of that source, or
implicit ones if the source is complete), else uniformly from all negatives as above. Absent pictures then follow the
source mix of the class's present pictures, so the look of a source (e.g. V3Det web photos vs EntitySeg scenes) is no
cue for present / absent.
hard_absent_share (default 0 = off, everything as before; basic-v6 on, its meta.json sampler_defaults 0.9): releases
with hard_negatives.parquet (basic-v6, hard_negatives.py) hold, per (prompt, source), a list of scene-fitting absent
pictures. With source_match on, each absent trial of a (prompt, donor source) group that has a list comes from that list
(uniform) with probability hard_absent_share, else as above. The hard draws use their own random stream, so share 0
gives exactly the epochs of the code before this option.

min_rel_side (default 0 = all): targets whose longer side is below this fraction of the picture's longer side are
never drawn (column rel_side; from the release after basic-v3 on).

Text options (all off by default; user 2026-11-24, for ablations): synonym_p = probability that a trial's text is
replaced by a random synonym of its prompt (the normalised labels of all sources on the node); definition_p =
probability that the prompt's definition is appended ("<text>, <definition>", as in DetCLIP), never one that names
a held-out category unless definition_heldout=True; template = format string around the final text, e.g.
"a photo of a {}". Absent trials copy the final text of their donor.

    s = SearchSampler(index_dir)            # K=300, r=2, absent=0.5
    trials = s.epoch(e, seed=0)             # DataFrame, one row per trial, deterministic in (seed, e)

Visual prompts (releases with vp_* tables, e.g. basic-v2): every trial also gets `vp_idx`, a row of
vp_boxes / vp_features: uniform among the prompt's candidates (vp_candidates) that are not in the target picture's
image group and not a near-duplicate of the target picture (vp_neardup); -1 if none is left. Drawn with a separate
random stream after everything else, so the other columns equal those of a release without visual prompts.
"""
# ruff: noqa: E702, E501  (the reference's own one-line statements and line lengths, kept verbatim)
from pathlib import Path

import numpy as np
import pandas as pd

BOX = ['box_x', 'box_y', 'box_w', 'box_h']


def fill(count, draws, r):
    """Water-filling over the cells of one class: cell i gets at most r * count[i]; as even as possible."""
    cap = r * count.astype(float)
    a = np.zeros(len(count))
    free = cap > 0
    left = float(draws)
    while left > 1e-9 and free.any():
        add = np.minimum(left / free.sum(), cap - a) * free
        a += add
        left -= add.sum()
        free &= (cap - a) > 1e-9
    return a


class SearchSampler:
    def __init__(self, index_dir, K=300, r=2, absent=0.5, synonym_p=0.0, definition_p=0.0, template=None,
                 definition_heldout=False, source_match=False, min_rel_side=0.0, hard_absent_share=0.0):
        self.K, self.r, self.absent = K, r, absent
        self.hard_absent_share = hard_absent_share
        self.source_match, self.min_rel_side = source_match, min_rel_side
        self.synonym_p, self.definition_p, self.template = synonym_p, definition_p, template
        rd = lambda n, **kw: pd.read_parquet(f'{index_dir}/{n}.parquet', **kw)  # noqa: E731
        self.ex = rd('examples')
        ep = rd('example_prompts')
        assert (self.ex['example_id'].to_numpy() == np.arange(len(self.ex))).all()
        assert ep['example_id'].is_monotonic_increasing
        self.ep = ep.reset_index(drop=True)
        self.ep_off = np.searchsorted(ep['example_id'].to_numpy(), np.arange(len(self.ex)))
        self.n_prompts = self.ex['n_prompts'].to_numpy()
        self.w = self._expected_draws()
        # negatives
        pr = rd('prompts').set_index('prompt')
        self.srcs = [c[len('n_implicit_neg_'):] for c in pr.columns if c.startswith('n_implicit_neg_')]
        self.n_exp = pr['n_explicit_neg'].to_dict()
        self.n_imp = {x: v for x, v in zip(pr.index, pr[[f'n_implicit_neg_{s}' for s in self.srcs]].to_numpy())}
        neg = rd('neg_explicit')
        self.neg_src, self.neg_img = neg['source'].to_numpy(), neg['image'].to_numpy()
        self.neg_idx = neg['image_idx'].to_numpy()  # canvit: image_idx carried
        self.neg_by_node = {m: g.to_numpy() for m, g in pd.Series(np.arange(len(neg))).groupby(neg['node'].to_numpy())}
        imp = rd('implicit_images')
        self.imp_source, self.imp_image = imp['source'].to_numpy(), imp['image'].to_numpy()
        self.imp_idx = imp['image_idx'].to_numpy()  # canvit: image_idx carried
        src = np.array([x.split('/')[0] for x in self.imp_source])
        self.imp_by_src = {s: np.flatnonzero(src == s) for s in self.srcs}
        pres = rd('implicit_present')
        self.pres_off = np.searchsorted(pres['img'].to_numpy(), np.arange(len(imp) + 1))
        self.pres_code = pres['node_code'].to_numpy()
        self.imgs_by_code = {c: g.to_numpy() for c, g in pres['img'].groupby(pres['node_code'])}
        nodes = rd('nodes')
        self.code = dict(zip(nodes['node'], nodes['node_code']))
        self.node_of = nodes['node'].to_numpy()
        a = rd('ancestors')
        self.anc = a.groupby('node_code')['anc_code'].apply(list).to_dict()
        if Path(f'{index_dir}/isa.parquet').exists():  # a kind of x outside the tree blocks x too (not for explicit)
            a = pd.concat([a, rd('isa')])
        self.desc = a.groupby('anc_code')['node_code'].apply(list).to_dict()
        v = rd('val')
        v = v[~v['present']]
        self.val_absent = {x: set(zip(g['source'], g['image'])) for x, g in v.groupby('prompt')}
        self._block, self._exp, self._rare = {}, {}, {}
        pt = rd('prompt_texts')
        self.synonyms = {x: list(v) for x, v in zip(pt['prompt'], pt['synonyms']) if len(v)}
        ok = pt['definition'].ne('') & (definition_heldout | ~pt['definition_mentions_heldout'])
        self.definition = dict(zip(pt.loc[ok, 'prompt'], pt.loc[ok, 'definition']))
        self.hard = {}
        if hard_absent_share > 0:
            assert source_match, 'hard_absent_share needs source_match'
            hn = rd('hard_negatives', columns=['prompt', 'source', 'image', 'image_idx'])  # canvit: image_idx carried
            self.hard = {k: (g['image'].to_numpy(), g['image_idx'].to_numpy()) for k, g in hn.groupby(['prompt', 'source'])}
        self.vp = Path(f'{index_dir}/vp_candidates.parquet').exists()
        if self.vp:
            vc = rd('vp_candidates')
            self.vp_by_prompt = {x: g.to_numpy() for x, g in vc.groupby('prompt')['vp_idx']}
            self.vp_group = rd('vp_boxes', columns=['image_group'])['image_group'].to_numpy()
            nd = rd('vp_neardup')
            self.vp_block = set(zip(nd['target_image_idx'].tolist(), nd['prompt_image_group'].tolist()))
            self.im_group = rd('images', columns=['image_group'])['image_group'].to_numpy()  # canvit: no im_key

    def visual_prompts(self, prompts, image_idx, rng):
        """vp_idx per trial: uniform among the prompt's candidates outside the target's image group and not a
        near-duplicate of the target picture (rejection sampling, then the full list); -1 if none."""
        out = np.full(len(prompts), -1, dtype='int64')
        for t, (x, i) in enumerate(zip(prompts, image_idx)):
            lst = self.vp_by_prompt.get(x)
            if lst is None:
                continue
            g = self.im_group[i]
            for c in lst[rng.integers(len(lst), size=8)]:
                if self.vp_group[c] != g and (i, self.vp_group[c]) not in self.vp_block:
                    out[t] = c
                    break
            else:
                ok = [c for c in lst if self.vp_group[c] != g and (i, self.vp_group[c]) not in self.vp_block]
                if ok:
                    out[t] = ok[rng.integers(len(ok))]
        return out

    def _expected_draws(self):
        """w per example: class cap K, then water-filling over the 9 cells with at most r draws per example."""
        ex = self.ex
        cls, ci = np.unique(ex['class'].to_numpy(), return_inverse=True)
        cell = ex['cell'].to_numpy().astype(int)
        cnt = np.zeros((len(cls), 9))
        use = ex['rel_side'].to_numpy() >= self.min_rel_side if self.min_rel_side > 0 else np.ones(len(ex), bool)
        np.add.at(cnt, (ci[use], cell[use]), 1)
        n = cnt.sum(1)
        alloc = np.array([fill(c, min(k, self.K), self.r) for c, k in zip(cnt, n)])
        per = np.divide(alloc, cnt, out=np.zeros_like(alloc), where=cnt > 0)
        return per[ci, cell] * use

    # --- negatives -------------------------------------------------------------------------------------------
    def has_negatives(self, x):
        return self.n_exp.get(x, 0) + self.n_imp[x].sum() > 0 if x in self.n_imp else False

    def _blocking(self, x):
        """codes of the nodes that make an implicit image no negative of x: x, below x, above x"""
        if x not in self._block:
            c = self.code[x]
            self._block[x] = np.array([c, *self.desc.get(c, []), *self.anc.get(c, [])])
        return self._block[x]

    def _ok(self, i, x):
        p = self.pres_code[self.pres_off[i]:self.pres_off[i + 1]]
        return not np.isin(p, self._blocking(x)).any() and \
            (self.imp_source[i], self.imp_image[i]) not in self.val_absent.get(x, ())

    def _explicit(self, x):
        """explicit negatives of x: at x or above it, one per picture, without val absent trials"""
        if x not in self._exp:
            nodes = [x, *self.node_of[self.anc.get(self.code[x], [])]]
            idx = np.concatenate([self.neg_by_node.get(m, np.empty(0, 'int64')) for m in nodes])
            keys = pd.Series(list(zip(self.neg_src[idx], self.neg_img[idx])))
            va = self.val_absent.get(x, set())
            keep = ~keys.duplicated().to_numpy() & np.array([k not in va for k in keys], bool)
            self._exp[x] = idx[keep]
        return self._exp[x]

    def _implicit(self, x, s, m, rng):
        """m implicit negatives of x from source s: rejection sampling, or from the full list when they are rare"""
        pool = self.imp_by_src[s]
        if self.n_imp[x][self.srcs.index(s)] < 0.05 * len(pool):
            if (x, s) not in self._rare:
                bad = np.zeros(len(self.imp_source), bool)
                for c in self._blocking(x):
                    if c in self.imgs_by_code:
                        bad[self.imgs_by_code[c]] = True
                lst = pool[~bad[pool]]
                va = self.val_absent.get(x, set())
                self._rare[(x, s)] = np.array([i for i in lst if (self.imp_source[i], self.imp_image[i]) not in va],
                                              dtype='int64')
            lst = self._rare[(x, s)]
            return lst[rng.integers(len(lst), size=m)] if len(lst) else np.empty(0, 'int64')
        out = []
        while len(out) < m:
            for i in pool[rng.integers(len(pool), size=2 * (m - len(out)) + 8)]:
                if self._ok(i, x):
                    out.append(i)
                    if len(out) == m:
                        break
        return np.array(out, dtype='int64')

    def negatives(self, x, m, rng):
        """m random negatives (source, image, image_idx) of prompt x, uniform over all its negatives"""
        cnt = np.r_[self.n_exp.get(x, 0), self.n_imp[x]].astype(float)
        ks = rng.multinomial(m, cnt / cnt.sum())
        src, img, idx = [], [], []  # canvit: image_idx carried
        if ks[0] and len(self._explicit(x)):  # (empty only if all were val absent trials)
            lst = self._explicit(x)
            j = lst[rng.integers(len(lst), size=ks[0])]
            src.append(self.neg_src[j]); img.append(self.neg_img[j]); idx.append(self.neg_idx[j])
        for s, k in zip(self.srcs, ks[1:]):
            if k:
                i = self._implicit(x, s, k, rng)
                src.append(self.imp_source[i]); img.append(self.imp_image[i]); idx.append(self.imp_idx[i])
        return np.concatenate(src), np.concatenate(img), np.concatenate(idx)

    def negatives_from(self, x, s, m, rng):
        """m random negatives of prompt x from source s (uniform over its negatives there); None if s has none"""
        lst = self._explicit(x)
        lst = lst[self.neg_src[lst] == s]
        n_imp = int(self.n_imp[x][self.srcs.index(s)]) if s in self.srcs else 0
        if len(lst) + n_imp == 0:
            return None
        k_exp = rng.binomial(m, len(lst) / (len(lst) + n_imp))
        src, img, idx = [], [], []  # canvit: image_idx carried
        if k_exp:
            j = lst[rng.integers(len(lst), size=k_exp)]
            src.append(self.neg_src[j]); img.append(self.neg_img[j]); idx.append(self.neg_idx[j])
        if m - k_exp:
            i = self._implicit(x, s, m - k_exp, rng)
            src.append(self.imp_source[i]); img.append(self.imp_image[i]); idx.append(self.imp_idx[i])
        return np.concatenate(src), np.concatenate(img), np.concatenate(idx)

    def _texts(self, prompts, text, rng):
        """apply the text options to the drawn texts"""
        if not (self.synonym_p or self.definition_p or self.template):
            return text
        text = text.copy()
        u_syn, u_def = rng.random(len(text)), rng.random(len(text))
        for i, x in enumerate(prompts):
            if u_syn[i] < self.synonym_p and x in self.synonyms:
                v = self.synonyms[x]
                text[i] = v[rng.integers(len(v))]
            if u_def[i] < self.definition_p and x in self.definition:
                text[i] = f'{text[i]}, {self.definition[x]}'
            if self.template:
                text[i] = self.template.format(text[i])
        return text

    # --- epoch ------------------------------------------------------------------------------------------------
    def epoch(self, e, seed=0):
        rng = np.random.default_rng([seed, e])
        w = self.w
        k = np.floor(w).astype(int) + (rng.random(len(w)) < w - np.floor(w))
        eid = np.repeat(np.arange(len(w)), k)
        j = self.ep_off[eid] + (rng.random(len(eid)) * self.n_prompts[eid]).astype(int)
        ep = self.ep.iloc[j]
        text = np.where(rng.random(len(eid)) < 0.5, ep['text_orig'].to_numpy(), ep['text_norm'].to_numpy())
        text = self._texts(ep['prompt'].to_numpy(), text.astype(object), rng)
        ex = self.ex.iloc[eid]
        pres = pd.DataFrame({'present': True, 'example_id': eid, 'source': ex['source'].to_numpy(),
                             'image': ex['image'].to_numpy(), 'image_idx': ex['image_idx'].to_numpy(),  # canvit
                             'prompt': ep['prompt'].to_numpy(), 'text': text})
        for c in BOX:
            pres[c] = ex[c].to_numpy()
        n_abs = int(round(len(pres) * self.absent / (1 - self.absent)))
        ok = np.flatnonzero(pres['prompt'].map(self.has_negatives).to_numpy())
        pick = np.sort(rng.choice(ok, size=n_abs, replace=n_abs > len(ok)))
        donor = pres.iloc[pick][['prompt', 'text', 'source']].reset_index(drop=True)
        parts = []
        if not self.source_match:
            for x, g in donor.groupby('prompt', sort=True):
                s, im, ii = self.negatives(x, len(g), rng)  # canvit: image_idx carried
                parts.append(pd.DataFrame({'source': s, 'image': im, 'image_idx': ii, 'prompt': x,
                                           'text': g['text'].to_numpy()[:len(s)]}))
        else:
            rng_h = np.random.default_rng([seed, e, 2])  # hard draws only (unused at share 0)
            for (x, src), g in donor.groupby(['prompt', 'source'], sort=True):
                m, s_h, im_h, ii_h = len(g), [], [], []
                if (x, src) in self.hard:
                    lst, lst_idx = self.hard[(x, src)]
                    k = int(rng_h.binomial(m, self.hard_absent_share))
                    j = rng_h.integers(len(lst), size=k)
                    s_h, im_h, ii_h = [src] * k, list(lst[j]), list(lst_idx[j])  # canvit: image_idx carried
                    m -= k
                if m:
                    got = self.negatives_from(x, src, m, rng)
                    s, im, ii = got if got is not None else self.negatives(x, m, rng)  # canvit: image_idx carried
                else:
                    s, im, ii = np.empty(0, object), np.empty(0, object), np.empty(0, 'int64')
                s, im = np.concatenate([np.array(s_h, object), s]), np.concatenate([np.array(im_h, object), im])
                ii = np.concatenate([np.array(ii_h, 'int64'), ii])
                parts.append(pd.DataFrame({'source': s, 'image': im, 'image_idx': ii, 'prompt': x,
                                           'text': g['text'].to_numpy()[:len(s)]}))
        ab = pd.concat(parts, ignore_index=True).assign(present=False, example_id=-1)
        out = pd.concat([pres, ab], ignore_index=True)
        out = out.iloc[rng.permutation(len(out))].reset_index(drop=True)
        if self.vp:
            idx = out['image_idx'].to_numpy()  # canvit: the carried image_idx (the reference looks it up)
            out['vp_idx'] = self.visual_prompts(out['prompt'].to_numpy(), idx, np.random.default_rng([seed, e, 1]))
        return out
