#!/usr/bin/env bash
# One-shot environment setup for Google Cloud TPU v6e-4 (Trillium, 4 chips, 128 GB HBM).
set -euo pipefail

echo "=== 1. Creating Python virtualenv ==="
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

echo "=== 2. Installing JAX for Cloud TPU (libtpu) ==="
pip install -U "jax[tpu]" -f https://storage.googleapis.com/jax-releases/libtpu_releases.html

echo "=== 3. Installing goyff dependencies ==="
pip install -U \
  "flax>=0.10.0" \
  "optax>=0.2.4" \
  "keras>=3.8.0" \
  "keras-hub>=0.33.0" \
  "transformers>=4.48.0" \
  "datasets>=3.2.0" \
  "duckdb>=1.1.0" \
  "numpy>=2.0.0" \
  "tqdm>=4.66.0"

echo "=== 4. Verifying TPU devices ==="
KERAS_BACKEND=jax python -c "
import jax, flax, keras, keras_hub
devs = jax.devices()
print('JAX:', jax.__version__, '| Devices:', len(devs), devs)
print('Flax:', flax.__version__, '| Keras:', keras.__version__, '| KerasHub:', keras_hub.__version__)
assert len(devs) >= 1 and devs[0].platform == 'tpu', f'Expected TPU devices, got {devs}'
print('TPU setup verified OK!')
"
