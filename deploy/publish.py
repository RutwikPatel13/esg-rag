"""Publish the app to a Hugging Face Docker Space. Run by hand; nothing else runs it.

    python deploy/publish.py --dry-run                           # show the plan; no network at all
    python deploy/publish.py --dry-run --stage deploy/out/space  # also copy the Space files there (for docker build)
    python deploy/publish.py                                     # do it

What a real run does, in order:
  1. checks the token (whoami), then scans every outgoing file for secrets
     and aborts on any match (the dump is scanned as SQL via pg_restore);
  2. creates the private dataset Rutwik45/esg-rag-index (if missing) and
     uploads deploy/out/esg.dump as esg.dump;
  3. creates the public Space Rutwik45/esg-report-search (Docker, cpu-basic,
     if missing), then sets its secrets and variables;
  4. uploads the Space files in one commit, which starts the build.
Re-running is safe: existing repos are reused, secrets and variables are
upserted, and unchanged LFS content is not uploaded again.

Values from .env are sent only as Space secrets and are never printed.
Make the snapshot first:  docker exec esg-rag-db-1 pg_dump -U esg -d esg -Fc --no-owner --no-acl > deploy/out/esg.dump
"""

import argparse
import re
import shutil
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "deploy"))
from hf_http import Hub, Upload, sha256_file  # noqa: E402

DATASET = "Rutwik45/esg-rag-index"
SPACE = "Rutwik45/esg-report-search"
SNAPSHOT = ROOT / "deploy" / "out" / "esg.dump"

# Only what the API imports at runtime (see the Dockerfile).
RUNTIME_MODULES = ["__init__", "config", "models", "db", "index", "search", "answer", "feedback", "api"]
SECRET_NAMES = ["HF_TOKEN", "GEMINI_API_KEY", "GROQ_API_KEY"]  # ESG_RAG_SEC_USER_AGENT is pipeline-only
SECRET_PATTERNS = [
    re.compile(rb"hf_[A-Za-z0-9]{30,}"),
    re.compile(rb"gsk_[A-Za-z0-9]{20,}"),
    re.compile(rb"(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{20,}"),  # the lookbehind skips words like "risk-adjusted"
    re.compile(rb"AIza[0-9A-Za-z_-]{35}"),
]


def load_env(path: Path) -> dict[str, str]:
    env = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            env[key.strip().removeprefix("export ").strip()] = value.strip().strip("'\"")
    return env


def space_files() -> dict[str, Path]:
    """Path in the Space repo -> local file."""
    files = {
        "Dockerfile": ROOT / "deploy" / "Dockerfile",
        "README.md": ROOT / "deploy" / "README.md",
        "deploy/requirements.txt": ROOT / "deploy" / "requirements.txt",
        "deploy/entrypoint.sh": ROOT / "deploy" / "entrypoint.sh",
        "deploy/hf_http.py": ROOT / "deploy" / "hf_http.py",
        "deploy/log_sync.py": ROOT / "deploy" / "log_sync.py",
    }
    files |= {f"src/esg_rag/{m}.py": ROOT / "src" / "esg_rag" / f"{m}.py" for m in RUNTIME_MODULES}
    dist = ROOT / "web" / "dist"
    if not (dist / "index.html").is_file():
        raise SystemExit("web/dist is not built: cd web && pnpm build")
    for f in sorted(dist.rglob("*")):
        if f.is_file() and f.suffix != ".map":  # source maps are not needed to run
            files[f"web/dist/{f.relative_to(dist).as_posix()}"] = f
    return files


def space_variables(log_sync: bool) -> dict[str, str]:
    return {
        "ESG_RAG_LLM_ORDER": "gemini,groq",
        "ESG_RAG_INDEX_REPO": DATASET,
        "ESG_RAG_LOG_SYNC": "1" if log_sync else "0",
    }


# ---------------------------------------------------------------- secret scan


def find_secrets(data: bytes, values: list[bytes]) -> list[str]:
    """Names of what matched: a known secret value, or a key-shaped string."""
    hits = [f"pattern {p.pattern[:12]!r}" for p in SECRET_PATTERNS if p.search(data)]
    hits += ["a value from .env" for v in values if v and v in data]
    return hits


def dump_as_sql(dump: Path) -> Iterator[bytes]:
    """The custom-format dump is compressed, so scan its SQL instead."""
    for cmd in (["pg_restore", "-f", "-", str(dump)], ["docker", "exec", "-i", "esg-rag-db-1", "pg_restore", "-f", "-"]):
        if not shutil.which(cmd[0]):
            continue
        stdin = open(dump, "rb") if cmd[0] == "docker" else None
        try:
            proc = subprocess.Popen(cmd, stdin=stdin, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            tail = b""
            for block in iter(lambda: proc.stdout.read(1 << 20), b""):
                # Overlap blocks so a key split across two reads is still seen.
                yield tail + block
                tail = block[-200:]
            if proc.wait() == 0:
                return
        finally:
            if stdin:
                stdin.close()
    raise SystemExit("cannot read the dump as SQL to scan it (need pg_restore, or the esg-rag-db-1 container running)")


def scan(files: dict[str, Path], dump: Path | None, secret_values: list[str], extra: dict[str, str]) -> None:
    values = [v.encode() for v in secret_values if len(v) >= 8]
    bad = []
    for name, path in files.items():
        if hits := find_secrets(path.read_bytes(), values):
            bad.append(f"{name}: {', '.join(hits)}")
    for key, value in extra.items():
        if hits := find_secrets(value.encode(), values):
            bad.append(f"variable {key}: {', '.join(hits)}")
    if dump is not None:
        for block in dump_as_sql(dump):
            if hits := find_secrets(block, values):
                bad.append(f"esg.dump: {', '.join(hits)}")
                break
    if bad:
        raise SystemExit("ABORTED, secret-like content in outgoing files:\n  " + "\n  ".join(bad))
    print(f"secret scan: clean ({len(files)} Space files{', esg.dump as SQL' if dump else ''}, {len(extra)} variables)")


# ---------------------------------------------------------------- main


def human(n: int) -> str:
    return f"{n / 1e6:.1f} MB" if n >= 1e6 else f"{n / 1e3:.1f} KB"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true", help="print the plan and scan for secrets; no network calls")
    parser.add_argument("--stage", type=Path, help="copy the Space files into this directory (for a local docker build)")
    parser.add_argument("--env", type=Path, default=ROOT / ".env")
    parser.add_argument("--snapshot", type=Path, default=SNAPSHOT)
    parser.add_argument("--skip-snapshot", action="store_true", help="do not upload the dump (the dataset already has it)")
    parser.add_argument("--log-sync", action="store_true", help="turn on the query-log backup to the dataset")
    args = parser.parse_args()

    env = load_env(args.env)
    secrets = {k: env[k] for k in SECRET_NAMES if env.get(k)}
    if "HF_TOKEN" not in secrets:
        raise SystemExit(f"HF_TOKEN missing from {args.env}")
    if not {"GEMINI_API_KEY", "GROQ_API_KEY"} & set(secrets):
        raise SystemExit("need GEMINI_API_KEY or GROQ_API_KEY in .env: the Space has no local LLM")
    files = space_files()
    variables = space_variables(args.log_sync)
    dump = None if args.skip_snapshot else args.snapshot
    if dump is not None and not dump.is_file():
        raise SystemExit(f"{dump} not found; make it first (see this script's docstring)")

    print("Plan")
    if dump is not None:
        print(f"  dataset {DATASET} (private): create if missing; upload esg.dump ({human(dump.stat().st_size)}, sha256 {sha256_file(dump)[:12]}…)")
    else:
        print(f"  dataset {DATASET}: unchanged (--skip-snapshot)")
    print(f"  space   {SPACE} (public, sdk docker, hardware cpu-basic): create if missing")
    print(f"  secrets {', '.join(secrets)}  (values from {args.env.name}, never printed)")
    for k, v in variables.items():
        print(f"  variable {k}={v}")
    total = sum(p.stat().st_size for p in files.values())
    print(f"  upload {len(files)} files to the Space ({human(total)}), one commit:")
    for name, path in files.items():
        print(f"    {name:44} {human(path.stat().st_size):>9}")

    # Exact-value check for secret-named keys only: plain settings in .env
    # (e.g. ESG_RAG_LLM_ORDER=gemini,groq) legitimately appear in the code.
    secret_values = [v for k, v in env.items() if k in SECRET_NAMES or re.search(r"(KEY|TOKEN|SECRET|PASSWORD)$", k)]
    scan(files, dump, secret_values, variables)

    if args.stage:
        if args.stage.exists():
            shutil.rmtree(args.stage)
        for name, path in files.items():
            (args.stage / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, args.stage / name)
        print(f"staged the Space files in {args.stage}")
    if args.dry_run:
        print("dry run: nothing was created or uploaded")
        return

    hub = Hub(secrets["HF_TOKEN"])
    me = hub.whoami()
    role = (me.get("auth", {}).get("accessToken") or {}).get("role")
    print(f"token belongs to {me.get('name')} (role {role})")
    if role == "read":
        raise SystemExit("HF_TOKEN is read-only; publishing needs a write or fine-grained token")
    if not me.get("isPro"):
        # Per the Hub API spec, docker Spaces on free cpu-basic need a PRO subscription.
        print("warning: this account is not PRO; the Hub may refuse a docker Space on cpu-basic")

    if dump is not None:
        created = hub.create_repo(DATASET, "dataset", private=True)
        print(f"dataset {DATASET}: {'created' if created else 'exists'}; uploading esg.dump …")
        print("  " + hub.upload(DATASET, "dataset", [Upload("esg.dump", dump.read_bytes())], "Index snapshot (pg_dump -Fc)"))

    created = hub.create_repo(SPACE, "space", private=False, sdk="docker", hardware="cpu-basic",
                              short_description="Search and cited answers over S&P 1500 ESG reports")
    print(f"space {SPACE}: {'created' if created else 'exists'}")
    for key, value in secrets.items():
        hub.upsert_space_setting(SPACE, "secrets", key, value)
    for key, value in variables.items():
        hub.upsert_space_setting(SPACE, "variables", key, value)
    print(f"  set {len(secrets)} secrets and {len(variables)} variables")
    url = hub.upload(SPACE, "space", [Upload(n, p.read_bytes()) for n, p in files.items()], "Deploy esg-rag")
    print(f"  uploaded {len(files)} files: {url}")
    print(f"build logs: https://huggingface.co/spaces/{SPACE}?logs=build")


if __name__ == "__main__":
    main()
