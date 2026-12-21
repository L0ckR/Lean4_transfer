"""Compile the small Lean library and kernel-check generated batches in a temporary directory."""

import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

MODULES = (
    "Bridge",
    "Reflect",
    "Polynomial",
    "Guarded",
    "Batch",
    "Natural",
    "Separation",
)
HERE = Path(__file__).resolve().parent


def check_lean(files, binary="lean"):
    executable = shutil.which(binary)
    if not executable:
        raise SystemExit("Install Lean 4.24.0 or pass --lean /path/to/lean")
    executable = str(Path(executable).absolute())
    with TemporaryDirectory() as work:
        d = Path(work)
        shutil.copyfile(HERE / "lean-toolchain", d / "lean-toolchain")
        env = dict(os.environ, LEAN_PATH=work, LEAN_NUM_THREADS="1")

        def run(*cmd):
            res = subprocess.run(
                [executable, *cmd],
                text=True,
                check=False,
                encoding="utf-8",
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                env=env,
                cwd=d,
                timeout=600,
            )
            if res.returncode:
                raise RuntimeError(" ".join(cmd) + "\n" + res.stdout[:2000])
            return res.stdout

        version = run("--version")
        if "version 4.24.0," not in version:
            raise SystemExit("Expected Lean 4.24.0, got " + version)
        for name in MODULES:
            path = name + ".lean"
            shutil.copyfile(HERE / "lean" / path, d / path)
            run("-o", name + ".olean", path)
        reports = {}
        for name, content in sorted(files.items()):
            if not name.endswith(".lean"):
                continue
            if Path(name).name != name:
                raise ValueError(name)
            (d / name).write_bytes(content)
            reports[name] = run(name)
            print("Lean OK:", name, flush=True)
        return reports
