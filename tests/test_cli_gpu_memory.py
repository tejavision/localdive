"""``gpu_memory_gb()`` keeps the cards it can read when nvidia-smi prints N/A for one (issue #173)."""

from __future__ import annotations

import subprocess

from localdive import cli


class _Completed:
    def __init__(self, stdout: str) -> None:
        self.stdout = stdout


def _fake_smi(monkeypatch, stdout: str = "", *, error: BaseException | None = None) -> None:
    monkeypatch.setattr(cli.shutil, "which", lambda name: "/usr/bin/nvidia-smi")

    def run(*args: object, **kwargs: object) -> _Completed:
        if error is not None:
            raise error
        return _Completed(stdout)

    monkeypatch.setattr(cli.subprocess, "run", run)


def test_reads_the_largest_card(monkeypatch) -> None:
    _fake_smi(monkeypatch, "8192\n24576\n")
    assert cli.gpu_memory_gb() == 24.0


def test_skips_a_card_that_reports_na(monkeypatch) -> None:
    _fake_smi(monkeypatch, "24576\n[N/A]\n")
    assert cli.gpu_memory_gb() == 24.0


def test_all_cards_na_is_no_gpu(monkeypatch) -> None:
    _fake_smi(monkeypatch, "[N/A]\n[N/A]\n")
    assert cli.gpu_memory_gb() == 0.0


def test_missing_nvidia_smi_is_no_gpu(monkeypatch) -> None:
    monkeypatch.setattr(cli.shutil, "which", lambda name: None)
    assert cli.gpu_memory_gb() == 0.0


def test_timeout_is_no_gpu(monkeypatch) -> None:
    _fake_smi(monkeypatch, error=subprocess.TimeoutExpired("nvidia-smi", 2))
    assert cli.gpu_memory_gb() == 0.0
