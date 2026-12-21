"""Run traceability: which code a run executed, and not clobbering an existing run.

`write_run_metadata` records the commit, the uncommitted changes and the machine in
`<logdir>/meta.json` (plus `uncommitted.patch` when the tree is dirty).
`check_logdir_available` refuses a logdir that already holds a run.
"""

import json
import os
import pathlib
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
from datetime import datetime

from hydra.experimental.callback import Callback

META_FILENAME = "meta.json"
PATCH_FILENAME = "uncommitted.patch"

# Files only a started run leaves behind. `.hydra/` is deliberately not one of them:
# Hydra creates it before `main` runs, and a launch rejected by `validate_config`
# leaves nothing else, so it must not block the corrected relaunch.
_RUN_MARKERS = (META_FILENAME, "latest.pt", "console.log", "metrics.jsonl", "events.out.tfevents*")


class LogdirExistsError(RuntimeError):
    """The logdir already holds a run and `overwrite=True` was not passed."""


def check_logdir_available(logdir, overwrite=False):
    """Raise `LogdirExistsError` if `logdir` already holds a run, unless `overwrite`."""
    if overwrite:
        return
    logdir = pathlib.Path(logdir).expanduser()
    found = sorted(path.name for marker in _RUN_MARKERS for path in logdir.glob(marker))
    if found:
        raise LogdirExistsError(
            f"{logdir} already contains a run (found {', '.join(found)}). "
            "Choose another logdir, or pass overwrite=True to reuse this one."
        )


class ProtectLogdir(Callback):
    """Hydra callback that runs the logdir check before Hydra writes `.hydra/`.

    By the time `main` runs, Hydra has already replaced `<logdir>/.hydra/` with the new
    run's config, so a check there is too late to leave the first run untouched.
    """

    def on_run_start(self, config, **kwargs):
        try:
            check_logdir_available(config.logdir, config.overwrite)
        except LogdirExistsError as e:
            # Hydra downgrades any `Exception` raised by a callback to a warning and
            # carries on; SystemExit is not one, so it does stop the launch.
            raise SystemExit(f"[train] ERROR: {e}") from e


def _run(args, cwd=None, env=None):
    """Stdout (bytes) of a command, or None if it is missing or fails."""
    try:
        return subprocess.run(args, cwd=cwd, env=env, capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None


def _text(output):
    return None if output is None else output.decode(errors="replace").strip()


def _uncommitted_patch(root):
    """Diff (bytes) from HEAD to the working tree, or None if git fails.

    Untracked, non-ignored files are included: the run may import them, so HEAD plus
    the patch would not reproduce it otherwise. They are registered in a throwaway copy
    of the index, leaving the user's staging area alone.
    """
    git_dir = _text(_run(["git", "rev-parse", "--absolute-git-dir"], root))
    if git_dir is None:
        return None
    with tempfile.TemporaryDirectory() as tmp:
        tmp_index = pathlib.Path(tmp) / "index"
        index = pathlib.Path(git_dir) / "index"
        if index.exists():
            shutil.copy(index, tmp_index)
        env = {**os.environ, "GIT_INDEX_FILE": str(tmp_index)}
        if _run(["git", "add", "--intent-to-add", "."], root, env) is None:
            return None
        # The explicit flags shield the patch from user git config that would make it
        # impossible to apply (external diff tools, colors, missing prefixes).
        flags = ["--binary", "--no-ext-diff", "--no-textconv", "--no-color", "--src-prefix=a/", "--dst-prefix=b/"]
        return _run(["git", "diff", *flags, "HEAD"], root, env)


def git_state(repo_dir):
    """`(info, patch)` for the repo holding `repo_dir`.

    `info` has `git_sha`, `git_branch` and `git_dirty`; each is None when unknown (no
    repo, no git binary, or a detached HEAD for the branch).
    """
    info = {"git_sha": None, "git_branch": None, "git_dirty": None}
    root = _text(_run(["git", "rev-parse", "--show-toplevel"], repo_dir))
    sha = _text(_run(["git", "rev-parse", "--verify", "HEAD"], root)) if root else None
    if not sha:
        return info, None
    info["git_sha"] = sha
    info["git_branch"] = _text(_run(["git", "symbolic-ref", "--short", "--quiet", "HEAD"], root))
    patch = _uncommitted_patch(root)
    if patch is not None:
        info["git_dirty"] = bool(patch)
    return info, patch


def _visible_gpus():
    """Names of the GPUs this process can see, or None if there are none.

    Asks nvidia-smi rather than torch, which would initialize CUDA before the env
    workers are started.
    """
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible == "":
        return None
    select = [] if visible is None else ["-i", visible]
    names = _text(_run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader", *select]))
    return names.splitlines() if names else None


def write_run_metadata(logdir, repo_dir):
    """Write `<logdir>/meta.json` (and `uncommitted.patch` if dirty); return the metadata."""
    logdir = pathlib.Path(logdir)
    info, patch = git_state(repo_dir)
    meta = {
        **info,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
        "hostname": socket.gethostname(),
        "gpu": _visible_gpus(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "command": shlex.join(sys.orig_argv),
        "date": datetime.now().astimezone().isoformat(timespec="seconds"),
    }

    patch_path = logdir / PATCH_FILENAME
    if patch:
        patch_path.write_bytes(patch)
        print(f"[train] WARNING: the working tree has uncommitted changes; saved to {patch_path}.")
    else:
        # With overwrite=True, the previous run's patch does not describe this one.
        patch_path.unlink(missing_ok=True)
    if info["git_sha"] is None:
        print("[train] WARNING: no git commit found; meta.json will not identify the code of this run.")
    elif info["git_dirty"] is None:
        print("[train] WARNING: could not read the working tree state; meta.json records git_dirty as null.")

    (logdir / META_FILENAME).write_text(json.dumps(meta, indent=2) + "\n")
    return meta
