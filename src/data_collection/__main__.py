# Runs the commands: python src/data_collection electricity | interchange | weather
import sys
from pathlib import Path

sys.path[0] = str(Path(__file__).resolve().parents[1])      # src/, so that this folder is imported as a package

from data_collection.commands import main

main(prog_name="python src/data_collection")
