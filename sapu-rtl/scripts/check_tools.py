"""Check availability of required EDA and Python tools for sapu-rtl."""

import importlib.util
import shutil
import sys

REQUIRED_BINS = {
    "verilator": "sudo apt-get install -y verilator  # or brew install verilator",
    "yosys": "sudo apt-get install -y yosys          # or brew install yosys",
    "make": "sudo apt-get install -y make            # or xcode-select --install",
}

REQUIRED_PY = {
    "cocotb": "pip install -r requirements.txt",
    "numpy": "pip install -r requirements.txt",
    "pytest": "pip install -r requirements.txt",
    "matplotlib": "pip install -r requirements.txt",
}


def main() -> int:
    missing = []
    for tool, cmd in REQUIRED_BINS.items():
        if shutil.which(tool) is None:
            missing.append((tool, cmd))

    for mod, cmd in REQUIRED_PY.items():
        if importlib.util.find_spec(mod) is None:
            missing.append((mod, cmd))

    if missing:
        print("Missing required tools for sapu-rtl:")
        for name, cmd in missing:
            print(f"  - {name:<12} -> install with: {cmd}")
        print("\nAlternatively, build and run the reproducible Docker image:")
        print("  docker build -t sapu-rtl . && docker run --rm sapu-rtl")
        return 1

    print("All required tools found: verilator, yosys, make, cocotb, numpy, pytest, matplotlib.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
