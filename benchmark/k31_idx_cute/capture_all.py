"""Check every stored query row in every captured layer by default."""
import sys

from capture_check import entrypoint


if __name__ == "__main__":
    sys.exit(entrypoint(default_max_per_layer=0))
