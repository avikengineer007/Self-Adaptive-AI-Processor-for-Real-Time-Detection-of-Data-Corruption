"""Check availability and versions of required EDA and Python tools for sapu-rtl."""

import importlib
import shutil
import subprocess
import sys

REQUIRED_BINS = {
    "verilator": (["verilator", "--version"], "sudo apt-get install -y verilator  # or brew install verilator"),
    "yosys": (["yosys", "-V"], "sudo apt-get install -y yosys          # or brew install yosys"),
    "make": (["make", "--version"], "sudo apt-get install -y make            # or xcode-select --install"),
}

REQUIRED_PY = {
    "cocotb": "pip install -r requirements.txt",
    "numpy": "pip install -r requirements.txt",
    "pytest": "pip install -r requirements.txt",
    "matplotlib": "pip install -r requirements.txt",
}


def main() -> int:
    missing = []
    found = []

    for tool, (ver_cmd, install_cmd) in REQUIRED_BINS.items():
        if shutil.which(tool) is None:
            missing.append((tool, install_cmd))
        else:
            res = subprocess.run(ver_cmd, capture_output=True, text=True, check=False)
            ver = (res.stdout or res.stderr).splitlines()[0] if (res.stdout or res.stderr) else "unknown"
            found.append((tool, ver))

    for mod, install_cmd in REQUIRED_PY.items():
        try:
            m = importlib.import_module(mod)
            ver = getattr(m, "__version__", "installed")
            found.append((mod, ver))
        except ImportError:
            missing.append((mod, install_cmd))

    if found:
        print("Found tools:")
        for name, ver in found:
            print(f"  + {name:<12}: {ver}")

    if missing:
        print("Missing required tools for sapu-rtl:")
        for name, cmd in missing:
            print(f"  - {name:<12} -> install with: {cmd}")
        print("\nAlternatively, build and run the reproducible Docker image:")
        print("  docker build -t sapu-rtl . && docker run --rm -v ${PWD}/results:/workspace/sapu-rtl/results sapu-rtl")
        return 1

    print("All required tools present.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
