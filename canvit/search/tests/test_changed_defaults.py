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


def test_d6_prompt_defaults_are_the_recipe_and_class_keeps_haozes():
    p = tyro.cli(cli.Command, args=PROMPT)
    c = tyro.cli(cli.Command, args=["search", "--cfg.run-group", "g", "--cfg.model-repo", "x.pt"])
    assert (p.cfg.peak_lr, p.cfg.weight_decay, p.cfg.warmup_steps, p.cfg.lr_schedule) == (4e-4, 1e-4, 0, "constant")
    assert (c.cfg.peak_lr, c.cfg.weight_decay, c.cfg.warmup_steps, c.cfg.lr_schedule) == (1e-4, 0.01, 500, "cosine")
    assert (p.rl.reward, p.rl.reward_center, p.rl.reward_scale) == ("fractional", "running_mean", "running_std")
    assert (c.rl.reward, c.rl.reward_center, c.rl.reward_scale) == ("terminal", "batch_mean", "batch_std")
    typed = tyro.cli(cli.Command, args=PROMPT + ["--cfg.peak-lr", "1e-3", "--rl.reward", "difference"])
    assert typed.cfg.peak_lr == 1e-3 and typed.rl.reward == "difference"
    # a prompt-cued run that relied on the old defaults keeps them
    rc = _record(PROMPT, cfg__peak_lr=1e-4, cfg__weight_decay=0.01, cfg__warmup_steps=500, cfg__lr_schedule="cosine",
                 rl__reward="terminal", rl__reward_center="batch_mean", rl__reward_scale="batch_std")
    cmd, drift = cli.command_from_run_config(rc)
    assert drift == []
    assert (cmd.cfg.peak_lr, cmd.cfg.warmup_steps, cmd.rl.reward, cmd.rl.reward_scale) == (1e-4, 500, "terminal",
                                                                                          "batch_std")


def test_d6_the_task_resolves_the_reward_without_the_cli():
    from canvit.search.config import PromptConfig, SearchConfig
    from canvit.search.task import SearchRunTask
    assert SearchRunTask(SearchConfig()).rl.reward == "terminal"
    assert SearchRunTask(SearchConfig(dataset="release", prompt=PromptConfig(cue="prompt"))).rl.reward == "fractional"


def test_d1_training_refuses_an_ignored_policy_lr():
    tyro.cli(cli.Command, args=PROMPT + ["--rl.policy-lr", "4e-4"]).check()  # = the LR used
    tyro.cli(cli.Command, args=PROMPT).check()  # the untouched default
    with pytest.raises(ValueError, match="policy-lr"):
        tyro.cli(cli.Command, args=PROMPT + ["--rl.policy-lr", "1e-3"]).check()


V5 = "/user/henrich1/u25995/jonathan/datasets/visual_search/search_release/basic-v5"


def test_row34_default_release_is_basic_v6_and_old_runs_keep_basic_v5():
    cmd = tyro.cli(cli.Command, args=PROMPT)
    assert cmd.cfg.release_dir.name == "basic-v6"
    # recorded with the old default: rebuilt on basic-v5
    cmd, drift = cli.command_from_run_config(_record(PROMPT, cfg__release_dir=V5))
    assert str(cmd.cfg.release_dir) == V5 and drift == []
    # a record without the field (before it existed): the old default
    cmd, drift = cli.command_from_run_config(_record(PROMPT, cfg__release_dir=None))
    assert str(cmd.cfg.release_dir) == V5 and drift == ["cfg.release_dir"]
    # a run that typed its release keeps it (the exp52a launcher passes the vast path explicitly)
    v6 = "/mnt/vast-nhr/projects/nib00021/jonathan/datasets/visual_search/search_release/basic-v6"
    typed = PROMPT + ["--cfg.release-dir", v6]
    cmd, drift = cli.command_from_run_config(_record(typed))
    assert str(cmd.cfg.release_dir) == v6 and drift == []


def test_row35_new_runs_select_on_the_selection_set_and_old_runs_keep_theirs():
    cmd = tyro.cli(cli.Command, args=PROMPT)
    assert cmd.cfg.cs18_val_part == "select" and cmd.cfg.best_criterion == "found_cell_last"
    # a record from before the fields existed (or with the old defaults): rebuilt with the old values
    cmd, drift = cli.command_from_run_config(_record(PROMPT, cfg__cs18_val_part=None, cfg__best_criterion=None))
    assert (cmd.cfg.cs18_val_part, cmd.cfg.best_criterion) == ("valid", "found_cell_mean")
    assert drift == ["cfg.best_criterion", "cfg.cs18_val_part"]
    cmd, drift = cli.command_from_run_config(_record(PROMPT, cfg__cs18_val_part="valid",
                                                     cfg__best_criterion="found_cell_mean"))
    assert (cmd.cfg.cs18_val_part, cmd.cfg.best_criterion) == ("valid", "found_cell_mean") and drift == []
    # row 34's seed runs typed select (and recorded found_cell_mean): kept
    cmd, drift = cli.command_from_run_config(_record(PROMPT + ["--cfg.cs18-val-part", "select"],
                                                     cfg__best_criterion=None))
    assert (cmd.cfg.cs18_val_part, cmd.cfg.best_criterion) == ("select", "found_cell_mean")
