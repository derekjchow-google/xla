#!/usr/bin/env -S uv run --script
#
# /// script
# requires-python = ">=3.12"
# dependencies = ["jax", "numpy", "gemma"]
# ///

import pdb


import jax
import numpy as np
from gemma import gm
import logging

print(f"jax version={jax.__version__}")
jax.config.update("jax_platforms", "cpu_client")

model = gm.nn.Gemma3_270M()
params = gm.ckpts.load_params(gm.ckpts.CheckpointPath.GEMMA3_270M_IT)

tokenizer = gm.text.Gemma3Tokenizer()
sampler = gm.text.Sampler(
    model=model,
    params=params,
    tokenizer=tokenizer,
)

print('Sampling')
out0 = sampler.sample("roses are red")
print(out0)

