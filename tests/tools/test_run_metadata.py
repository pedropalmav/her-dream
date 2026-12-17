import json
import os
import pathlib
import subprocess
import sys

import pytest
from omegaconf import OmegaConf

from her_dream.tools import run_metadata
from her_dream.tools.run_metadata import (
    LogdirExistsError,
    ProtectLogdir,
    check_logdir_available,
    git_state,
    write_run_metadata,
)

_REPO_ROOT = pathlib.Path(__file__).parents[2]


def _git(repo, *args):
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()


def _snapshot(root):
    """Relative path -> content of every file under `root`."""
    return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file() and ".git" not in p.parts}


@pytest.fixture(autouse=True)
def isolated_git(monkeypatch, tmp_path):
    """Keep the developer's git config, and any enclosing repo, out of the tests."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", os.devnull)
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    (root / "pkg").mkdir(parents=True)
    _git(root, "init", "-b", "main")
    _git(root, "config", "user.name", "t")
    _git(root, "config", "user.email", "t@example.com")
    (root / ".gitignore").write_text("logdir/\n")
    (root / "pkg" / "a.py").write_text("a = 1\n")
    (root / "gone.py").write_text("gone = 1\n")
    (root / "data.bin").write_bytes(bytes(range(256)))
    _git(root, "add", ".")
    _git(root, "commit", "-m", "init")
    return root


@pytest.fixture
def logdir(tmp_path):
    path = tmp_path / "run"
    path.mkdir()
    return path


class TestCheckLogdirAvailable:
    def test_missing_logdir_is_available(self, tmp_path):
        check_logdir_available(tmp_path / "new")

    def test_hydra_dir_alone_is_not_a_run(self, logdir):
        (logdir / ".hydra").mkdir()
        (logdir / ".hydra" / "config.yaml").write_text("seed: 0\n")
        check_logdir_available(logdir)

    @pytest.mark.parametrize(
        "marker", ["meta.json", "latest.pt", "console.log", "metrics.jsonl", "events.out.tfevents.123.host"]
    )
    def test_any_run_file_blocks(self, logdir, marker):
        (logdir / marker).touch()
        with pytest.raises(LogdirExistsError, match="overwrite=True"):
            check_logdir_available(logdir)
        check_logdir_available(logdir, overwrite=True)


class TestProtectLogdir:
    def test_raises_system_exit_which_hydra_does_not_swallow(self, logdir):
        (logdir / "latest.pt").touch()
        config = OmegaConf.create({"logdir": str(logdir), "overwrite": False})
        with pytest.raises(SystemExit, match="already contains a run"):
            ProtectLogdir().on_run_start(config)

    def test_overwrite_passes(self, logdir):
        (logdir / "latest.pt").touch()
        ProtectLogdir().on_run_start(OmegaConf.create({"logdir": str(logdir), "overwrite": True}))

    def test_relaunching_train_leaves_the_first_run_untouched(self, logdir):
        """Through the real entry point, since Hydra writes `.hydra/` before `main`."""
        (logdir / ".hydra").mkdir()
        (logdir / ".hydra" / "config.yaml").write_text("seed: first\n")
        (logdir / "console.log").write_text("first run\n")
        before = _snapshot(logdir)
        result = subprocess.run(
            [sys.executable, str(_REPO_ROOT / "train.py"), f"logdir={logdir}", "seed=7"],
            cwd=logdir.parent,
            capture_output=True,
            text=True,
        )
        assert result.returncode != 0
        assert "already contains a run" in result.stderr
        assert _snapshot(logdir) == before


class TestGitState:
    def test_clean_tree(self, repo):
        info, patch = git_state(repo)
        assert info == {"git_sha": _git(repo, "rev-parse", "HEAD"), "git_branch": "main", "git_dirty": False}
        assert patch == b""

    def test_detached_head_has_no_branch(self, repo):
        _git(repo, "checkout", "--detach")
        info, _ = git_state(repo)
        assert info["git_branch"] is None
        assert info["git_sha"]

    def test_ignored_files_do_not_make_it_dirty(self, repo):
        (repo / "logdir").mkdir()
        (repo / "logdir" / "latest.pt").touch()
        assert git_state(repo)[0]["git_dirty"] is False

    def test_outside_a_repo(self, tmp_path):
        info, patch = git_state(tmp_path)
        assert info == {"git_sha": None, "git_branch": None, "git_dirty": None}
        assert patch is None

    def test_without_a_git_binary(self, repo, monkeypatch):
        monkeypatch.setenv("PATH", "")
        assert git_state(repo)[0]["git_sha"] is None

    def test_patch_on_the_sha_reproduces_the_tree(self, repo, tmp_path):
        (repo / "pkg" / "a.py").write_text("a = 2\n")  # unstaged
        (repo / "pkg" / "staged.py").write_text("s = 1\n")
        _git(repo, "add", "pkg/staged.py")
        (repo / "pkg" / "untracked ñ.py").write_text("u = 1\n")
        (repo / "pkg" / "__init__.py").touch()  # untracked and empty
        (repo / "gone.py").unlink()
        (repo / "data.bin").write_bytes(bytes(reversed(range(256))))
        # User config that would otherwise produce a patch `git apply` rejects.
        _git(repo, "config", "diff.noprefix", "true")
        _git(repo, "config", "color.ui", "always")
        status = _git(repo, "status", "--porcelain")

        # From a subdirectory: the patch must still cover the whole repo.
        info, patch = git_state(repo / "pkg")
        assert info["git_dirty"] is True
        assert _git(repo, "status", "--porcelain") == status  # staging area untouched

        clone = tmp_path / "clone"
        _git(tmp_path, "clone", str(repo), str(clone))
        _git(clone, "checkout", info["git_sha"])
        (tmp_path / "p.patch").write_bytes(patch)
        _git(clone, "apply", str(tmp_path / "p.patch"))
        assert _snapshot(clone) == _snapshot(repo)


class TestWriteRunMetadata:
    def test_clean_run(self, repo, logdir, monkeypatch):
        monkeypatch.setenv("SLURM_JOB_ID", "12")
        monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "3")
        meta = write_run_metadata(logdir, repo)
        assert json.loads((logdir / "meta.json").read_text()) == meta
        assert meta["git_sha"] == _git(repo, "rev-parse", "HEAD")
        assert meta["git_dirty"] is False
        assert (meta["slurm_job_id"], meta["slurm_array_task_id"]) == ("12", "3")
        assert meta["hostname"] and meta["command"] and meta["date"]
        assert not (logdir / "uncommitted.patch").exists()

    def test_dirty_run_saves_patch_and_warns(self, repo, logdir, capsys):
        (repo / "pkg" / "a.py").write_text("a = 2\n")
        assert write_run_metadata(logdir, repo)["git_dirty"] is True
        assert b"+a = 2" in (logdir / "uncommitted.patch").read_bytes()
        assert "WARNING" in capsys.readouterr().out

    def test_clean_overwrite_drops_the_stale_patch(self, repo, logdir):
        (logdir / "uncommitted.patch").write_text("old")
        write_run_metadata(logdir, repo)
        assert not (logdir / "uncommitted.patch").exists()

    def test_outside_a_repo_still_writes_nulls(self, tmp_path, logdir, monkeypatch):
        monkeypatch.delenv("SLURM_JOB_ID", raising=False)
        write_run_metadata(logdir, tmp_path)
        meta = json.loads((logdir / "meta.json").read_text())
        assert meta["git_sha"] is None
        assert meta["git_dirty"] is None
        assert meta["slurm_job_id"] is None

    def test_no_visible_gpu(self, monkeypatch):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
        assert run_metadata._visible_gpus() is None
