"""Sequential observation capture + FFN campaign. Run in model Python 3.11 env."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--libero-python", type=Path, default=os.environ.get("LIBERO_PYTHON"))
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    lab = here.parents[1]
    source = lab / "src"
    if not (source / "openpi/models_pytorch/pi0_pytorch.py").is_file():
        raise SystemExit("Existing OpenPI source not found; nothing installed")
    client = source.parent / "packages/openpi-client/src"
    for p in (client / "openpi_client",
              here / "capture_ffn_observations.py", here / "campaign_layer_sensitivity.py",
              here / "pilot_layer_sensitivity.py"):
        if not p.exists():
            raise SystemExit(f"Missing: {p}")
    env = os.environ.copy()
    for name in ("OPENPI_CHECKPOINT_DIR", "OPENPI_DATA_HOME", "LIBERO_OBSERVATION"):
        if env.get(name):
            env[name] = str(Path(env[name]).expanduser().resolve())
    env["PYTHONPATH"] = os.pathsep.join((str(source), str(client), env.get("PYTHONPATH", "")))
    env["JAX_PLATFORMS"] = "cpu"
    env["PYTHONUNBUFFERED"] = "1"
    checked = subprocess.run([sys.executable, "-u", str(here / "pilot_layer_sensitivity.py"),
                              "--preflight-only"], cwd=lab, env=env, text=True, capture_output=True)
    print(checked.stdout, flush=True)
    if checked.returncode:
        print(checked.stderr, flush=True)
        return checked.returncode
    ready = json.loads(checked.stdout)["ready"]
    if args.check_only:
        return 0 if ready else 2
    if not ready:
        raise SystemExit("Not ready; existing processes left untouched")

    if args.libero_python is None:
        parser.error("Set --libero-python or LIBERO_PYTHON to the LIBERO interpreter.")
    sim_python = args.libero_python.expanduser().absolute()
    if not sim_python.is_file():
        parser.error(f"LIBERO interpreter not found: {sim_python}")
    for name in ("LIBERO_CONFIG_PATH", "LIBERO_OSMESA_LIB_DIR"):
        value = env.get(name)
        if not value or not Path(value).expanduser().is_dir():
            parser.error(f"Set {name} to an existing directory.")
        env[name] = str(Path(value).expanduser().resolve())
    libero_source = lab / "third_party/libero"
    if not (libero_source / "libero").is_dir():
        raise SystemExit(f"LIBERO source not found: {libero_source}")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    out = lab / "outputs/ffn_layer_sensitivity" / f"campaign_{stamp}"
    out.mkdir(parents=True, exist_ok=False)
    print("CAMPAIGN OUTPUT:", out, flush=True)
    with (out / "runner.log").open("x", encoding="utf-8", buffering=1) as log:
        def run(argv, process_env, workdir=lab):
            log.write("COMMAND: " + " ".join(map(str, argv)) + "\n")
            with subprocess.Popen(list(map(str, argv)), cwd=workdir, env=process_env,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, bufsize=1) as proc:
                for line in proc.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                code = proc.wait()
            if code:
                raise RuntimeError(f"Child exited with code {code}; see {out / 'runner.log'}")

        sim_env = env.copy()
        sim_env["PYTHONPATH"] = os.pathsep.join((str(libero_source), str(client)))
        sim_env["MUJOCO_GL"] = "osmesa"
        sim_env["PYOPENGL_PLATFORM"] = "osmesa"
        sim_env["LD_LIBRARY_PATH"] = sim_env["LIBERO_OSMESA_LIB_DIR"] + (
            os.pathsep + sim_env["LD_LIBRARY_PATH"] if sim_env.get("LD_LIBRARY_PATH") else "")
        observations = out / "observations"
        run([sim_python, "-u", here / "capture_ffn_observations.py", "--output-dir", observations],
            sim_env, source.parent)
        run([sys.executable, "-u", here / "campaign_layer_sensitivity.py",
             "--manifest", observations / "manifest.json", "--output-dir", out / "analysis"], env)
    print("CAMPAIGN COMPLETED:", out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
