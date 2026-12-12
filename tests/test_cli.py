import re

import numpy as np
import pytest

from building_heat_model.cli import load_checkpoint, main, save_checkpoint


def _clean(text: str) -> str:
    text = re.sub(r"\x1b\[[0-9;]*m", "", text)
    return re.sub(r"\s+", " ", text)


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory, models):
    path = tmp_path_factory.mktemp("ckpt")
    for kind, model in models.items():
        save_checkpoint(model, path / f"{kind}.pt")
    return path


def test_simulate_prints_a_weekly_summary_and_writes_the_series(tmp_path, capsys):
    out = tmp_path / "run.npz"
    assert main(["simulate", "--out", str(out)]) == 0
    text = _clean(capsys.readouterr().out)
    assert "6720 steps" in text and "outage h" in text and "10.0" in text
    saved = np.load(out)
    assert saved["t_meas"].shape == (6721,) and saved["outage"].sum() == 40


def test_report_prints_recovered_r_and_c_next_to_the_truth(ckpt, capsys):
    assert main(["report", "--checkpoints", str(ckpt)]) == 0
    text = _clean(capsys.readouterr().out)
    assert "truth 2.500 12.000" in text
    assert re.search(r"grey-box 2\.5\d\d 1[12]\.\d{3}", text)
    assert "black-box GRU" in text and "outage day" in text


def test_whatif_command_prints_both_schedules(ckpt, capsys):
    assert main(["whatif", "--model", "greybox", "--checkpoints", str(ckpt)]) == 0
    text = _clean(capsys.readouterr().out)
    assert "constant 21 C" in text and "energy saved by setback 16 C" in text


def test_checkpoint_round_trip_preserves_every_tensor(models, tmp_path):
    save_checkpoint(models["gru"], tmp_path / "g.pt")
    loaded = load_checkpoint("gru", tmp_path / "g.pt")
    a, b = models["gru"].state_dict(), loaded.state_dict()
    assert all((a[k] == b[k]).all() for k in a)


def test_fit_command_reports_recovery_and_saves_weights(tmp_path, capsys):
    out = tmp_path / "rc.pt"
    assert main(["fit", "--model", "rc", "--out", str(out)]) == 0
    text = _clean(capsys.readouterr().out)
    assert "rc: best epoch" in text and "R = " in text
    assert out.exists()


def test_unknown_model_is_rejected():
    with pytest.raises(SystemExit):
        main(["fit", "--model", "lstm"])
