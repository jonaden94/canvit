"""The search defaults changed by the audit (2026-12-11, row 29; ``cli.CHANGED_DEFAULTS``): today's runs get the new
value, a run recorded before keeps its own when rebuilt (``harness.evaluate``) or resumed."""
import pytest
import tyro

from canvit.harness import cli

PROMPT = ["search", "--cfg.run-group", "g", "--cfg.model-repo", "x.pt", "--cfg.retina", "r0",
          "--cfg.dataset", "release", "--cfg.prompt.cue", "prompt"]


def _record(argv, **drop_or_set):
    """A run config as ``harness.run`` writes it, with recorded fields removed (value None) or set."""
    rc = cli.run_config_of(tyro.cli(cli.Command, args=argv), argv)
    for key, value in drop_or_set.items():
        *path, name = key.split("__")
        d = rc["resolved"]
        for part in path:
            d = d[part]
        if value is None:
            del d[name]
        else:
            d[name] = value
    return rc


def test_d3_today_centres_the_picture_map_with_its_init():
    cmd = tyro.cli(cli.Command, args=PROMPT + ["--cfg.prompt.cosine-map"])
    assert cmd.cfg.prompt.cosine_centre == "visual"
    assert cmd.cfg.prompt.cosine_init == (17.9, 12.47, -2.65, 18.0, 10.0, -3.57)
    cmd.check()


def test_d3_an_old_run_keeps_its_plain_map():
    argv = PROMPT + ["--cfg.prompt.cosine-map"]
    # C1-like: recorded before cosine_centre existed, with the then-default picture init
    rc = _record(argv, cfg__prompt__cosine_centre=None,
                 cfg__prompt__cosine_init=[17.9, 12.47, -2.65, 12.96, 7.66, -4.42])
    cmd, drift = cli.command_from_run_config(rc)
    assert cmd.cfg.prompt.cosine_centre == "none"
    assert cmd.cfg.prompt.cosine_init == (17.9, 12.47, -2.65, 12.96, 7.66, -4.42)
    assert drift == ["cfg.prompt.cosine_centre"]  # the record lacks it; the value is the old one
    cmd.check()
    # a final run typed both: unchanged
    typed = argv + ["--cfg.prompt.cosine-centre", "visual", "--cfg.prompt.cosine-init", "17.9", "12.47", "-2.65",
                    "18", "10", "-3.57"]
    cmd, drift = cli.command_from_run_config(_record(typed))
    assert drift == [] and cmd.cfg.prompt.cosine_centre == "visual"


@pytest.mark.parametrize("flags", [["--cfg.prompt.cosine-centre", "none"],
                                   ["--cfg.prompt.cosine-init", "17.9", "12.47", "-2.65", "12.96", "7.66", "-4.42"]])
def test_d4_training_refuses_a_picture_init_that_does_not_fit_the_centring(flags):
    cmd = tyro.cli(cli.Command, args=PROMPT + ["--cfg.prompt.cosine-map", *flags])
    with pytest.raises(ValueError, match="picture cosine init"):
        cmd.check()


def test_d5_the_prompt_modules_follow_the_backbone_and_old_runs_keep_head():
    cmd = tyro.cli(cli.Command, args=PROMPT)
    assert cmd.cfg.prompt.optim_group is None and cmd.cfg.prompt.scene_optim_group is None
    rc = _record(PROMPT, cfg__prompt__optim_group="head", cfg__prompt__scene_optim_group=None)  # exp48-frozen-like
    cmd, drift = cli.command_from_run_config(rc)
    assert cmd.cfg.prompt.optim_group == "head" and cmd.cfg.prompt.scene_optim_group == "head"
    assert drift == ["cfg.prompt.scene_optim_group"]
