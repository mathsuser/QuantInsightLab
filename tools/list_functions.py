# tools/list_functions.py

import os
import argparse

def list_functions(src_dir="src"):
    for root, _, files in os.walk(src_dir):
        for file in files:
            if file.endswith(".py") and file != "__init__.py":
                path = os.path.join(root, file)
                print(f"\n📄 {os.path.relpath(path, src_dir)}")
                with open(path, "r") as f:
                    for line in f:
                        if line.strip().startswith("def ") or line.strip().startswith("class "):
                            print("   ", line.strip())

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="List functions and classes in src/ directory")
    parser.add_argument("--src", default="src", help="Path to source directory (default: src/)")
    args = parser.parse_args()

    list_functions(args.src)
