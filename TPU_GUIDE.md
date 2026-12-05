# Running `goyff` on Google Cloud TPU `v6e-4` (4 × Trillium)

This guide covers creating a `v6e-4` TPU VM (4 chips, 128 GB HBM, ~3.67 PFLOPS BF16), running multi-chip SPMD training, pulling the checkpoints back to your laptop, and **deleting the TPU VM immediately** so you stop billing.

---

## 0. One-Time Local `gcloud` Setup (on your Arch laptop)

If you don't have `gcloud` logged in yet:
```bash
gcloud auth login
gcloud config set project YOUR_GCP_PROJECT_ID
gcloud services enable tpu.googleapis.com
```
*(Default zone below is **`europe-west4-a`** — Netherlands, which supports `v6e-4` Trillium TPUs.)*

---

## 1. Turn ON (Create) the `v6e-4` TPU VM

**Option A — Spot / Preemptible (~$3.30/hr, ~70% cheaper, recommended!):**
```bash
gcloud compute tpus tpu-vm create goyff-v6e \
  --zone=europe-west4-a \
  --accelerator-type=v6e-4 \
  --version=v2-alpha-tpuv6e \
  --spot
```

**Option B — On-Demand (~$11/hr, cannot be preempted):**
```bash
gcloud compute tpus tpu-vm create goyff-v6e \
  --zone=europe-west4-a \
  --accelerator-type=v6e-4 \
  --version=v2-alpha-tpuv6e
```

> **Billing starts as soon as this command finishes.** If `europe-west4-a` reports stockout, try `us-east1-d` or `us-central1-b`.

---

## 2. Connect to the TPU VM via SSH

```bash
gcloud compute tpus tpu-vm ssh goyff-v6e --zone=europe-west4-a
```

---

## 3. Clone `goyff` & Run Setup (inside the TPU VM)

```bash
git clone https://github.com/retroboydance/goyff.git
cd goyff
bash tpu_setup.sh
```
You should see `Devices: 4 [TpuDevice(id=0, ...), ..., TpuDevice(id=3, ...)]` and `TPU setup verified OK!`.

---

## 4. Run Training Inside `tmux` (So SSH Disconnects Don't Kill It)

Start a `tmux` session:
```bash
tmux new -s train
source .venv/bin/activate
```
*(To detach safely at any time: press `Ctrl+B` then `D`. To reattach later: `tmux attach -t train`.)*

### 4a. Fast 3-Step Multi-Chip Smoke Test (~2 min)
Verifies all 4 TPU chips, `ModernBERT-large` (`L=512`, global `B=256` = `64/chip`), 6 domains, and zero NaNs:
```bash
KERAS_BACKEND=jax python train.py --dataset mixed --predictor flow --scale v6e-4 --smoke-test
```

### 4b. Full 15-Epoch 6-Domain Flow JEPA (~1 hour total)
```bash
KERAS_BACKEND=jax python train.py --dataset mixed --predictor flow --scale v6e-4 --epochs 15
```
Best checkpoint saves automatically to `checkpoints/best_jepa_mixed_flow.pkl` after every improving epoch.

### 4c. Scaled Joint Bash+SQL Soft-Prompt Bridge (`Qwen2.5-Coder-1.5B`, ~10 min)
```bash
KERAS_BACKEND=jax python train_soft_prompt.py \
  --scale v6e-4 \
  --dataset nl2bash,spider \
  --jepa-checkpoint checkpoints/best_jepa_mixed_flow.pkl \
  --epochs 3 \
  --batch-size 16 \
  --max-seq-length 256
```
Best adapter saves to `checkpoints/best_soft_prompt_nl2bash_spider.pkl`.

---

## 5. Copy Checkpoints Back to Your Local Machine

Run this **from your local Arch laptop** (in `/home/archibald/goyff/`):
```bash
mkdir -p checkpoints/v6e_large
gcloud compute tpus tpu-vm scp \
  goyff-v6e:~/goyff/checkpoints/best_jepa_mixed_flow.pkl \
  goyff-v6e:~/goyff/checkpoints/best_soft_prompt_nl2bash_spider.pkl \
  checkpoints/v6e_large/ \
  --zone=europe-west4-a
```

---

## 6. Turn OFF (DELETE) the TPU VM Immediately to Stop Billing!

> **CRITICAL:** Always **DELETE** the TPU VM when you finish (stopping alone can leave resources allocated). Run this from your local laptop:

```bash
gcloud compute tpus tpu-vm delete goyff-v6e --zone=europe-west4-a --quiet
```

Verify **zero** TPUs remain running:
```bash
gcloud compute tpus tpu-vm list --zone=europe-west4-a
```
It should print `Listed 0 items.`
