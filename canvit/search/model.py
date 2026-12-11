"""CanViT + the target-conditioned search head, in one ``nn.Module``.

Mirrors ``CanViTForSemanticSegmentation``: a bare CanViT (``.canvit``, pretraining-only
modules dropped) and a head (``.head``) applied outside the backbone forward, so a frozen
backbone still trains the head.
"""

from __future__ import annotations

import logging
from typing import cast, get_args

import torch
from torch import nn

from canvit.core.backbone import BackboneName, create_backbone
from canvit.core.model.base.config import rebuild_canvit_config, serialize_canvit_config
from canvit.core.model.base.impl import CanViT
from canvit.core.model.pretraining.impl import CanViTForPretraining
from canvit.core.model_source import load_pretraining

from .head import SearchHead

log = logging.getLogger(__name__)

PRETRAINING_ONLY_PREFIXES = ("scene_cls_head.", "scene_patches_head.", "cls_standardizers.", "scene_standardizers.")


class CanViTForVisualSearch(nn.Module):
    """``prompt_kw`` (prompt-cued search, ``prompt.py``): ``adaln``, ``tokens``, ``condition_heads`` and
    ``scene_grid`` (keep the pretraining scene head + that grid's standardizer, for the distill loss and the
    cosine baseline; None = drop them). Without it (``n_classes`` given) the class-cued model of COCO-Search18.
    ``head_kw['kind'] == 'xattn'``: the cross-attention readout ``PromptQueryHead`` (prompt-cued only) instead of
    the FiLM U-Net ``SearchHead``; ``width``, ``readout_layers``, ``readout_heads``, ``presence`` are its knobs."""

    def __init__(self, *, backbone_name: BackboneName, model_config: dict, n_classes: int | None,
                 glimpse_grid_size: int | None = None, prompt_kw: dict | None = None, **head_kw):
        super().__init__()
        cfg = rebuild_canvit_config(model_config)
        self.canvit = CanViT(backbone=create_backbone(backbone_name), cfg=cfg)
        self.backbone_name = backbone_name
        self.glimpse_grid_size = glimpse_grid_size
        self.canvit.glimpse_grid_size = glimpse_grid_size
        self.head_kw = dict(head_kw)
        self.prompt_kw = dict(prompt_kw) if prompt_kw is not None else None
        if head_kw.get("kind") == "xattn":  # the cross-attention readout (prompt-cued search only)
            from .head import PromptQueryHead
            if prompt_kw is None:
                raise ValueError("the cross-attention readout (head 'xattn') needs prompt-cued search: the prompt is "
                                 "its query")
            self.head = PromptQueryHead(canvas_dim=self.canvit.canvas_dim, prompt_dim=self.canvit.backbone.embed_dim,
                                        width=head_kw.get("width", 256), n_layers=head_kw.get("readout_layers", 2),
                                        n_heads=head_kw.get("readout_heads", 8),
                                        presence=head_kw.get("presence", False))
        else:
            self.head = SearchHead(canvas_dim=self.canvit.canvas_dim, n_classes=n_classes, **head_kw)
        if self.prompt_kw is not None:
            from .prompt import PromptConditioning
            bb = self.canvit.backbone
            self.prompt = PromptConditioning(dim=bb.embed_dim, n_blocks=bb.n_blocks,
                                             adaln=self.prompt_kw["adaln"], tokens=self.prompt_kw["tokens"])
            self.prompt.attach(self.canvit)
            cond_dim = self.head_kw.get("cond_dim", 64)
            film = self.prompt_kw["condition_heads"] and head_kw.get("kind") != "xattn"  # xattn reads the prompt
            self.head_cond = nn.Linear(bb.embed_dim, cond_dim) if film else None
            self.scene: nn.ModuleDict | None = None
            if self.prompt_kw.get("scene_grid") is not None:
                self.scene = self._scene_modules(self.prompt_kw["teacher_dim"], self.prompt_kw["scene_grid"])
            self.register_parameter("cos_w", None)
            if self.prompt_kw.get("cosine_map") is not None:  # (w_h, w_p, b_p) per prompt type: prompt.cosine_map
                if self.scene is None or not isinstance(self.head, SearchHead):
                    raise ValueError("cosine_map needs the scene head (scene_grid) and the FiLM head")
                self.cos_w = nn.Parameter(torch.tensor([float(v) for v in self.prompt_kw["cosine_map"]]).view(2, 3))
                nn.init.zeros_(self.head.out.weight)  # the learned part starts at 0: step 0 = the map alone
                nn.init.zeros_(self.head.out.bias)
                if self.head.presence is not None:
                    nn.init.zeros_(self.head.presence.weight)
                    nn.init.zeros_(self.head.presence.bias)

    def _scene_modules(self, teacher_dim: int, grid: int) -> nn.ModuleDict:
        from canvit.core.standardizers import PatchStandardizer
        return nn.ModuleDict({"norm": nn.LayerNorm(self.canvit.canvas_dim),
                              "proj": nn.Linear(self.canvit.canvas_dim, teacher_dim),
                              "std": PatchStandardizer(grid_size=grid, embed_dim=teacher_dim)})

    def _load_scene_from(self, pretrained: CanViTForPretraining, grid: int, source: str) -> None:
        assert self.scene is not None
        g = str(grid)
        if g not in pretrained.scene_standardizers:
            raise ValueError(f"{source} has scene standardizers for grids "
                             f"{list(pretrained.scene_standardizers.keys())}, not {g}")
        self.scene["norm"].load_state_dict(pretrained.scene_patches_head["norm"].state_dict())
        self.scene["proj"].load_state_dict(pretrained.scene_patches_head["proj"].state_dict())
        self.scene["std"].load_state_dict(pretrained.scene_standardizers[g].state_dict())

    def attach_scene_head(self, pretrained: CanViTForPretraining, *, grid: int, source: str) -> None:
        """The cosine baseline on a prompt-cued checkpoint trained WITHOUT the scene head (``scene_grid`` None):
        add ``pretrained``'s scene head + grid standardizer (``pretrained`` = the backbone the run started from,
        ``cfg.model_repo``). Valid only for a frozen backbone, so this model's CanViT weights must EQUAL the
        source's (every tensor, exactly); refused otherwise. Eval only: the checkpoint's ``model_config`` is not
        changed."""
        if self.prompt_kw is None or self.scene is not None:
            raise ValueError("attach_scene_head: a prompt-cued model without a scene head only")
        src = {k: v for k, v in pretrained.state_dict().items()
               if not any(k.startswith(p) for p in PRETRAINING_ONLY_PREFIXES)}
        own = self.canvit.state_dict()
        if set(src) != set(own):
            raise ValueError(f"{source}: its CanViT keys differ from the checkpoint's "
                             f"({sorted(set(src) ^ set(own))[:5]} ...): not the backbone this run started from")
        diff = [k for k in own if not torch.equal(own[k].detach().cpu(), src[k].detach().cpu())]
        if diff:
            raise ValueError(f"the checkpoint's CanViT weights differ from {source} in {len(diff)} tensors (e.g. "
                             f"{diff[:3]}): a trained backbone, so the source's scene head does not fit it")
        dev = next(self.canvit.parameters()).device
        self.scene = self._scene_modules(pretrained.cfg.teacher_dim, grid).to(dev)
        self._load_scene_from(pretrained, grid, source)
        log.info("cosine baseline: scene head + grid-%d standardizer from %s (CanViT weights equal: %d tensors)",
                 grid, source, len(own))

    def init_state(self, *, batch_size: int, canvas_grid_size: int):
        return self.canvit.init_state(batch_size=batch_size, canvas_grid_size=canvas_grid_size)

    def search_head(self, x, cue):
        """The task head on canvas tokens ``x`` [B, G, G, D] for this batch's cue: a class index (class-cued) or a
        ``prompt.Prompt`` (its 1x1 vector FiLM-conditions the head, or a zero vector with condition_heads off)."""
        if self.prompt_kw is None:
            return self.head(x, cue)
        if self.head_kw.get("kind") == "xattn":
            return self.head(x, cue)
        if self.head_cond is not None:
            cond = self.head_cond(cue.vec)
        else:
            cond = cue.vec.new_zeros(cue.vec.shape[0], self.head_kw.get("cond_dim", 64))
        if self.head.presence_readout != "mean":  # exp52c: presence read at the final heatmap's top cell
            if self.cos_w is None:
                assert self.head.presence_readout == "top_nocos", "top_cos needs the cosine map"
                return self.head(x, None, cond=cond)
            c = self.cosine_map(x, cue)
            w = self.cos_w[cue.visual.long()]
            heat, pres = self.head(x, None, cond=cond, heat_add=w[:, 0, None, None] * c)
            if pres is not None and self.head.presence_readout == "top_cos":  # cosine at that same cell
                top = heat.detach().flatten(1).argmax(-1)
                pres = pres + w[:, 1] * c.flatten(1).gather(1, top[:, None])[:, 0] + w[:, 2]
            return heat, pres
        heat, pres = self.head(x, None, cond=cond)
        if self.cos_w is not None:  # cosine_map: the learned part adds to the zero-shot map
            c = self.cosine_map(x, cue)
            w = self.cos_w[cue.visual.long()]  # [B, 3]: each row's prompt type (0 text, 1 picture)
            heat = heat + w[:, 0, None, None] * c
            if pres is not None:
                pres = pres + w[:, 1] * c.flatten(1).amax(-1) + w[:, 2]
        return heat, pres

    cosine_centre: str = "none"
    """``--cfg.prompt.cosine-centre`` (set by the task from the run config, not a weight)."""

    def cosine_map(self, x, cue):
        """[B, G, G] cosine of the DINOv3 features predicted from canvas tokens ``x`` [B, G, G, D] (the scene head,
        destandardized) and the prompt's raw L2-normalised vector: the training-free baseline's map (centred per
        ``cosine_centre``, see ``centre_cosine_inputs``)."""
        b, g = x.shape[0], x.shape[1]
        scene = self.scene["std"].destandardize(self.predict_scene(x).float())  # type: ignore[index]
        assert scene.shape[1] == g * g, f"scene grid {scene.shape[1]} != canvas {g}x{g}"
        if self.cosine_centre == "none":
            return torch.nn.functional.cosine_similarity(scene, cue.raw[:, None].float(), dim=-1).view(b, g, g)
        scene, raw = centre_cosine_inputs(scene, cue.raw.float(), cue.visual, self.cosine_centre,
                                          self.scene["std"].mean)  # type: ignore[index]
        return torch.nn.functional.cosine_similarity(scene, raw[:, None], dim=-1).view(b, g, g)

    def predict_scene(self, x):
        """Standardized DINOv3 patch features predicted from canvas tokens ``x`` [B, G, G, D] -> [B, G*G, T]."""
        assert self.scene is not None
        return self.scene["proj"](self.scene["norm"](x.flatten(1, 2)))

    @classmethod
    def from_model_config(cls, mc: dict) -> CanViTForVisualSearch:
        """The architecture a ``search`` checkpoint's ``model_config`` records (backbone + head),
        with UNTRAINED weights: the caller loads the checkpoint's ``model_state`` into it."""
        return cls(backbone_name=cast(BackboneName, mc["backbone_name"]), model_config=mc["canvit"],
                   n_classes=mc["n_classes"], glimpse_grid_size=mc.get("glimpse_grid_size"),
                   prompt_kw=mc.get("prompt_kw"), **mc["head_kw"])

    @classmethod
    def from_pretrained_backbone(cls, pretrained_repo: str, *, n_classes: int | None, prompt_kw: dict | None = None,
                                 **head_kw) -> "CanViTForVisualSearch":
        """A pretrained CanViT (HF id, local HF dir or training ``.pt``) + a FRESH head (and fresh prompt
        conditioning; with ``prompt_kw['scene_grid']`` the pretraining scene head and that grid's standardizer)."""
        log.info("Loading pretrained CanViT from %s (fresh search head, cue: %s)", pretrained_repo,
                 "prompt" if prompt_kw is not None else f"{n_classes} classes")
        pretrained: CanViTForPretraining = load_pretraining(pretrained_repo)
        assert pretrained.backbone_name in get_args(BackboneName), f"unknown backbone {pretrained.backbone_name!r}"
        if prompt_kw is not None and prompt_kw.get("scene_grid") is not None:
            prompt_kw = dict(prompt_kw, teacher_dim=pretrained.cfg.teacher_dim)
        model = cls(backbone_name=cast(BackboneName, pretrained.backbone_name),
                    model_config=serialize_canvit_config(pretrained.cfg), n_classes=n_classes,
                    glimpse_grid_size=pretrained.glimpse_grid_size, prompt_kw=prompt_kw, **head_kw)
        base_sd = {k: v for k, v in pretrained.state_dict().items()
                   if not any(k.startswith(p) for p in PRETRAINING_ONLY_PREFIXES)}
        missing, unexpected = model.canvit.load_state_dict(base_sd, strict=False)
        assert not missing, f"Missing CanViT keys: {missing}"
        assert not unexpected, f"Unexpected CanViT keys: {unexpected}"
        if getattr(model, "scene", None) is not None:
            model._load_scene_from(pretrained, model.prompt_kw["scene_grid"], pretrained_repo)  # type: ignore[index]
        return model


def centre_cosine_inputs(scene: torch.Tensor, raw: torch.Tensor, visual: torch.Tensor, mode: str,
                         mean: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``--cfg.prompt.cosine-centre``: remove the component along the mean DINOv3 patch direction m
    (``mean`` [positions, 768] = the scene standardizer's mean, averaged over positions and normalised) from the
    predicted features ``scene`` [B, N, 768] and the prompt vectors ``raw`` [B, 768] of the rows ``mode`` selects
    ('visual': ``visual`` rows; 'all': every row; 'none': unchanged). A cosine of the results is the cosine in the
    subspace orthogonal to m."""
    if mode == "none":
        return scene, raw
    if mode not in ("visual", "all"):
        raise ValueError(f"cosine centre mode {mode!r}: none / visual / all")
    m = torch.nn.functional.normalize(mean.float().mean(0), dim=0).to(scene.device)
    rows = visual.bool() if mode == "visual" else torch.ones_like(visual, dtype=torch.bool)

    def proj(v: torch.Tensor) -> torch.Tensor:
        return v - (v @ m).unsqueeze(-1) * m

    return (torch.where(rows[:, None, None], proj(scene), scene), torch.where(rows[:, None], proj(raw), raw))
