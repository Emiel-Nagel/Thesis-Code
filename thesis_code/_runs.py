import torch
import subprocess, shutil, datetime, os, base64, requests
from pathlib import Path
from collections.abc import Iterator
import logging
import importlib.util
import argparse
from typing import Any

from .srnn import SRNN
from .tasks import Task

REPO = "Emiel-Nagel/Thesis-Code"
CODE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = CODE_DIR / "outputs"
RUNS_DIR = CODE_DIR / "runs"
RUNS_TEMP_DIR = RUNS_DIR / "_runs_tmp"
CONFIG_DIR = RUNS_DIR / "scheduled"
DONE_DIR = CONFIG_DIR / "_done"

def generate_id() -> str:
    return str(datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))

def get_git_commit() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True, cwd=CODE_DIR,
    ).stdout.strip()

# def load_config(config_path: Path) -> Config:
#     spec = importlib.util.spec_from_file_location(config_path.stem, config_path)
#     mod = importlib.util.module_from_spec(spec)
#     spec.loader.exec_module(mod)
#     if not hasattr(mod, "cfg"):
#         raise AttributeError(f"{config_path} does not define a module-level `cfg`")
#     return mod.cfg

def load_task(file: Path) -> Task:
    spec = importlib.util.spec_from_file_location(file.stem, file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "task"):
        raise AttributeError(f"{file} does not define a module-level `task`")
    return mod.task

def get_run_name(file: Path) -> str:
    spec = importlib.util.spec_from_file_location(file.stem, file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "cfg"):
        raise AttributeError(f"{config_path} does not define a module-level `cfg`")
    return mod.cfg

def get_args(keymap: dict[str, Any]) -> list[Any]:
    p = argparse.ArgumentParser()
    for key, key_type in keymap.items():
        p.add_argument(f"--{key}", type=key_type, required=True)

    args = p.parse_args()
    return [getattr(args, key) for key in keymap.keys()]

def create_output_dir() -> Path:
    output_dir = OUTPUT_DIR / generate_id()
    output_dir.mkdir(parents=True, exist_ok=False)
    return output_dir

def create_experiment_dir(output_dir: Path, experiment_name: str) -> Path:
    experiment_dir = output_dir / experiment_name
    experiment_dir.mkdir(parents=True, exist_ok=True)

    helpers_dir = experiment_dir / "helpers"
    helpers_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(CODE_DIR / "thesis_code" / "plotting.py", helpers_dir / "plotting.py")
    shutil.copy2(CODE_DIR / "thesis_code" / "analysis.py", helpers_dir / "analysis.py")
    (helpers_dir / "__init__.py").touch()
    return experiment_dir

def create_run_dir(experiment_dir: Path, cfg: Config) -> Path:
    run_dir = experiment_dir / cfg.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    cfg.save_json(run_dir)
    shutil.copy2(CODE_DIR / "scripts" / "analysis.ipynb", run_dir / "analysis.ipynb")
    return run_dir

def create_seed_dir(run_dir: Path, seed: int) -> Path:
    seed_dir = run_dir / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    return seed_dir

def iter_scheduled_runs() -> Iterator[tuple[Path, dict, str, Path]]:
    DONE_DIR.mkdir(exist_ok=True)
    print(sorted(CONFIG_DIR.glob("*.toml")))
    for config_path in sorted(CONFIG_DIR.glob("*.toml")):
        try:
            cfg = load_config(config_path)
            run_name = f"{generate_id()}-{cfg["run_name"]}"
            output_dir = create_output_dir(config_path, run_name)
        except (tomllib.TOMLDecodeError, KeyError, ValueError, OSError) as e:
            logging.error("Error: Skipping %s: %s", config_path.name, e)
            continue
        yield (config_path, cfg, run_name, output_dir)

def save_net(net: SRNN, optimizer: torch.optim.Optimizer, epoch: int, save_path: Path) -> None:
    try:
        torch.save({
            "model": net.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
        }, save_path)
        print(f"Successfully saved net as {save_path.name}")
    except Exception as e:
        print(f"Failed to save net as {save_path.name}, caused by {e!r}")

def push_output(output_dir: Path, branch_name: str) -> None:
    """
    Pushes the output to a new branch under 'outputs/'
    """
    token = os.environ["GITHUB_TOKEN"]
    message = f"Successfully completed run, added results for run {output_dir.name}"
    repo_url = f"https://api.github.com/repos/{REPO}"
    branch_name = f"outputs/{branch_name}"

    s = requests.Session()
    s.headers.update({
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    })

    def _call(method: str, path: str, **kw) -> dict:
        r = s.request(method, f"{repo_url}{path}", timeout=120, **kw)
        if not r.ok:
            raise RuntimeError(f"{method} {path} -> {r.status_code}: {r.text}")
        return r.json()

    files = [p for p in output_dir.rglob("*") if p.is_file()]
    if not files:
        print("Nothing to push")
        return
    too_big = [p for p in files if p.stat().st_size > 95 * 1024**2]
    if too_big:
        raise RuntimeError(f"Files too large for GitHub: {too_big}")

    r = s.get(f"{repo_url}/git/ref/heads/{branch_name}", timeout=120)
    if r.status_code == 200:
        raise RuntimeError(f"Branch {branch_name} already exists")
    if r.status_code != 404:
        raise RuntimeError(f"Could not check branch: {r.status_code}: {r.text}")

    # One blob per file
    entries = []
    for p in files:
        size = p.stat().st_size
        try:
            blob = _call("POST", "/git/blobs", json={
                "content": base64.b64encode(p.read_bytes()).decode(),
                "encoding": "base64",
            })
        except RuntimeError as e:
            raise RuntimeError(f"Failed on {p} ({size / 1024**2:.1f} MB): {e}") from e
        repo_path = p.relative_to(output_dir).as_posix()
        entries.append({"path": repo_path, "mode": "100644", "type": "blob", "sha": blob["sha"]})

    # Tree with NO base_tree -> contains only these files
    tree = _call("POST", "/git/trees", json={"tree": entries})

    try:
        commit = _call("POST", "/git/commits", json={
            "message": message, "tree": tree["sha"], "parents": [],
        })
        _call("POST", "/git/refs", json={"ref": f"refs/heads/{branch_name}", "sha": commit["sha"]})
    except Exception as e:
        print(f"Error pushing outputs to new branch {REPO}@{branch_name}: {e}")
        print(f"Keeping {output_dir} since the push failed")
        raise

    print(f"Created {REPO}@{branch_name} with {len(files)} files")
    # shutil.rmtree(output_dir)
    # print("Removed output directory after push")

def remove_config(config_path: Path):
    shutil.copy2(config_path, DONE_DIR / f"{config_path.name}.py")

def remove_output_dir(output_dir: Path) -> None:
    shutil.rmtree(output_dir)
    print("Removed output directory after push")