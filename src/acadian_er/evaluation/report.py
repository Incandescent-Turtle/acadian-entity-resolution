"""Write result tables (CSV + Markdown) and a run manifest."""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml

from ..config import Config, config_to_dict


def git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def library_git_state() -> dict:
    """The library's git commit and whether its working tree has uncommitted changes, found from
    where the package is installed (an editable install points at the checkout). Makes feature
    drift visible: a run made with an uncommitted library is flagged."""
    import json
    from importlib.metadata import PackageNotFoundError, distribution
    from urllib.parse import unquote, urlparse

    import genealogie_acadienne

    # A pinned (git) install records its commit in direct_url.json (PEP 610). Asking git where it
    # is installed would find the PROJECT's repository (.venv lives inside it) and report its commit.
    try:
        info = json.loads(distribution("genealogie-acadienne").read_text("direct_url.json") or "{}")
    except (PackageNotFoundError, ValueError):
        info = {}
    if "vcs_info" in info:
        return {"library_git_commit": info["vcs_info"].get("commit_id"),
                "library_uncommitted_changes": False}
    if info.get("dir_info", {}).get("editable") and info.get("url", "").startswith("file://"):
        where = unquote(urlparse(info["url"]).path)
    else:
        where = str(Path(genealogie_acadienne.__file__).resolve().parent)

    def git(*args: str) -> str | None:
        try:
            out = subprocess.run(["git", "-C", where, *args], capture_output=True, text=True, check=True)
            return out.stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    commit, status = git("rev-parse", "HEAD"), git("status", "--porcelain")
    return {"library_git_commit": commit,
            "library_uncommitted_changes": None if status is None else bool(status)}


def write_manifest(cfg: Config, out_dir: Path, **extra) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(config_to_dict(cfg), sort_keys=False),
                                         encoding="utf-8")
    manifest = {"created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "git_commit": git_commit(), **library_git_state(), "seed": cfg.seed, **extra}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def markdown_table(df: pd.DataFrame, floatfmt: str = ".3f") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for r in df.astype(object).itertuples(index=False):   # keep ints as ints
        cells = [format(v, floatfmt) if isinstance(v, float) else str(v) for v in r]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_report(summary: pd.DataFrame, per_query: pd.DataFrame, out_dir: Path, title: str,
                 ci: tuple[pd.DataFrame, pd.DataFrame] | None = None) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out_dir / "summary.csv", index=False)
    per_query.to_csv(out_dir / "per_query.csv", index=False)
    parts = [f"# {title}", ""]
    for tier, g in summary.groupby("tier", sort=False):
        parts += [f"## {tier}", "", markdown_table(g.drop(columns=["tier"])), ""]
    if ci is not None:
        parts += _ci_markdown(*ci)
    path = out_dir / "report.md"
    path.write_text("\n".join(parts), encoding="utf-8")
    if ci is not None:
        ci[0].to_csv(out_dir / "ci.csv", index=False)
        ci[1].to_csv(out_dir / "paired.csv", index=False)
    return path


def _ci_markdown(ci: pd.DataFrame, paired: pd.DataFrame) -> list[str]:
    """Report sections: MRR with 95% CI per method and tier, then the paired differences."""
    parts = ["# 95% bootstrap intervals (resampling queries)", "", "## MRR", ""]
    m = ci[ci["metric"] == "mrr"]
    wide = m.assign(v=[f"{e:.3f} [{lo:.3f}, {hi:.3f}]" for e, lo, hi in
                       zip(m["estimate"], m["lo"], m["hi"])]).pivot(
        index="method", columns="tier", values="v")
    wide = wide.loc[list(m["method"].drop_duplicates()), list(m["tier"].drop_duplicates())]
    parts += [markdown_table(wide.reset_index()), ""]
    if len(paired):
        parts += ["## Paired MRR differences (a - b, same resampled queries)", ""]
        p = paired.assign(**{"mrr_diff [95% CI]": [f"{e:+.3f} [{lo:+.3f}, {hi:+.3f}]" for e, lo, hi in
                                                    zip(paired["mrr_diff"], paired["lo"], paired["hi"])],
                             "excludes 0": paired["excludes_zero"].map({True: "yes", False: "no"})})
        parts += [markdown_table(p[["a", "b", "tier", "mrr_diff [95% CI]", "excludes 0"]]), ""]
    return parts


def write_ci_report(per_query: pd.DataFrame, out_dir: Path, title: str, ks: list[int],
                    n_resamples: int, seed: int) -> Path:
    """Recompute summary, CIs and report from a per_query table (no retraining)."""
    from .bootstrap import bootstrap_tables
    from .metrics import summarise

    ci = bootstrap_tables(per_query, ks, n_resamples, seed) if n_resamples > 0 else None
    return write_report(summarise(per_query, ks), per_query, out_dir, title, ci)
