"""Pruning old checkpoints must keep every adapter and everything the newest one needs to resume."""

from hermes_maia.train import RESUME_ONLY, prune_resume_state


def test_prune_keeps_adapters_and_the_newest_resume_state(tmp_path):
    files = ("adapter_model.safetensors", "trainer_state.json", *RESUME_ONLY)
    steps = (8, 12, 100)  # numeric order: a string sort would call checkpoint-8 the newest
    for step in steps:
        d = tmp_path / f"checkpoint-{step}"
        d.mkdir()
        for f in files:
            (d / f).write_text("x")
    (tmp_path / "final").mkdir()
    (tmp_path / "final" / "optimizer.pt").write_text("x")

    prune_resume_state(tmp_path)
    prune_resume_state(tmp_path)  # again, as after every save: nothing more goes

    for step in steps:
        kept = {p.name for p in (tmp_path / f"checkpoint-{step}").iterdir()}
        want = set(files) if step == 100 else {"adapter_model.safetensors", "trainer_state.json"}
        assert kept == want, step
    assert (tmp_path / "final" / "optimizer.pt").exists()
