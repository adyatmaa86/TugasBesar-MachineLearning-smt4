import os
import sys
import numpy as np
import pandas as pd
from IPython.display import display as ipython_display

os.system("color") if os.name == "nt" else None

CYAN = "\033[96m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
RED = "\033[91m"
MAGENTA = "\033[95m"
BOLD = "\033[1m"
RESET = "\033[0m"
PINK = "\033[38;5;201m"

try:
    from IPython.display import display
except ImportError:
    display = print


def bersihkan_layar():
    os.system("cls" if os.name == "nt" else "clear")


def cetak_header(judul, lebar=60):
    print(GREEN + "╔" + "═" * lebar + "╗" + RESET)
    print(GREEN + "║" + BOLD + YELLOW + f"  {judul}" + " " * (lebar - len(judul) - 3) + GREEN + "║" + RESET)
    print(GREEN + "╚" + "═" * lebar + "╝" + RESET)


def cetak_subheader(judul):
    print("\n" + CYAN + "=" * 60 + RESET)
    print(BOLD + GREEN + f"[{judul}]" + RESET)
    print(CYAN + "=" * 60 + RESET)


def cetak_df(df, max_rows=10):
    if len(df) > max_rows:
        display(df.head(max_rows))
        print(YELLOW + f"... dan {len(df) - max_rows} baris lainnya" + RESET)
    else:
        display(df)


def get_numeric_input(prompt, val_type=float, default=None, options=None):
    while True:
        prompt_str = f"{prompt} "
        if options:
            prompt_str += f"({'/'.join(map(str, options))}) "
        prompt_str += f"[Default: {default}]: " if default is not None else ": "
        val = input(prompt_str).strip()
        if val == "" and default is not None:
            return default
        try:
            val = val_type(val)
            if options and val not in options:
                print(BOLD + RED + f"Nilai harus salah satu dari: {options}" + RESET)
                continue
            return val
        except ValueError:
            print(BOLD + RED + "Input tidak valid." + RESET)
