# HANDOFF: things only Savi can do, with the cheapest option priced

Each entry is a roadmap item the nanoserve session could not finish on its
own. Nothing here has been started, bought or signed up for.

## 1. vLLM reference on a CUDA GPU (roadmap Dec-Feb, "same box as vLLM")

vLLM does not run on macOS. The roadmap's parity metric (90% of vLLM tokens/s
at concurrency 8, 100% at concurrency 1) needs one Linux box with an NVIDIA
GPU for about two hours per measurement round.

- Free option, use first: Kaggle gives 30 GPU-hours per week on a T4 at no
  cost and needs no card. The repo already has the notebook
  (`notebooks/nanoserve_gpu.ipynb`) and `bench/vllm_ref.py`. Savi must sign
  in to Kaggle (phone verification is required for GPU access) and run the
  notebook; the session cannot create the account. The 16 GB T4 limits the
  comparison to the 1B to 3B model, which is what the Dec-Feb row asks for.
- Paid option, only if the Kaggle quota is not enough: a rented RTX 4090 at
  roughly $0.35 to $0.45 per hour on RunPod or Vast.ai, about $1 per
  measurement round. Not needed for the Dec-Feb row.

## 2. Public endpoint and 99.9% uptime (roadmap Jun-Aug)

The plan is this Mac behind a free tunnel. Cloudflare Tunnel is free for this
use but requires a Cloudflare account and a domain in that account for a
named tunnel. Quick tunnels (`cloudflared tunnel --url`) need no account but
get a random hostname that changes on restart, which breaks "99.9% over 90
days". Tailscale Funnel is free, needs a Tailscale account (GitHub login
works) and gives a stable `*.ts.net` hostname with HTTPS. Recommendation:
Tailscale Funnel, zero cost, no domain. Savi must sign in to Tailscale on
this Mac once; the session will do the rest.

Status 2026-12-03: Tailscale is signed in. The node is `nanoserve` on
`nanoserve.tail0904da.ts.net`, running a userspace tailscaled under the
user. Two steps are Savi's:

1. Enable Funnel for the tailnet in the admin console (one click). Until
   then nothing is exposed. After it, the session runs only
   `tailscale --socket=$HOME/.local/share/tailscale/tailscaled.sock funnel --bg <nanoserve port>`.
2. Restart tailscaled after a reboot. `deploy/com.nanoserve.tailscaled.plist`
   is a user LaunchAgent: no sudo, it restarts at login and on exit. Loading
   it is a persistent login item, so it is left for Savi to install:

   ```bash
   sed "s|__HOME__|$HOME|g" deploy/com.nanoserve.tailscaled.plist > ~/Library/LaunchAgents/com.nanoserve.tailscaled.plist
   launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.nanoserve.tailscaled.plist
   ```

   Stop the nohup'd tailscaled first (`pkill -x tailscaled`), or the agent
   and the running daemon will both want the same socket.

The README states an uptime number only once a monitor has measured it.
