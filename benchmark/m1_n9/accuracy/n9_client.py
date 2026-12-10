#!/usr/bin/env python3
"""Run the unchanged I2 pack client with a per-collection cache namespace.

The salt is shared by T1/T2/T3 within this collection, never across settings.
Only transport cache isolation is adapted; prompts, generation and passes stay
the same. The parent owns the deadline and kills only this child process group.
"""
import importlib.util
import os
from pathlib import Path
import sys

spec = importlib.util.spec_from_file_location("i2_client", Path(__file__).with_name("acc_tok_client.py"))
client = importlib.util.module_from_spec(spec)
spec.loader.exec_module(client)
ask = client.Client.ask


def isolated_ask(self, prompt, extra=None):
    return ask(self, prompt, {**(extra or {}), "cache_salt": os.environ["N9_ACCURACY_CACHE_SALT"]})


client.Client.ask = isolated_ask
sys.exit(client.main())
