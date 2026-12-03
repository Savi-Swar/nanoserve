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

Status 2026-12-03: the endpoint is live at
`https://nanoserve.tail0904da.ts.net`. Savi enabled Funnel. Funnel proxies
only `127.0.0.1:8790`, where `serve.py --public` serves Qwen2.5-0.5B-Instruct
on the paged engine with max batch 4 and a queue of 8. The limits are in
`server/public_limits.py`:

- a body cap of 8 KB (413);
- a `max_tokens` cap of 128, and no `ignore_eos` (400);
- 20 requests per minute per client, keyed by the X-Forwarded-For header
  that Funnel sets;
- 120 requests per minute overall (429 with Retry-After).

All of these were checked through the public URL. The server and tailscaled
run under nohup, so neither survives a reboot. Both restart only from a user
LaunchAgent, which is a persistent login item and so is left for Savi to
install. No sudo is needed:

```bash
mkdir -p ~/.local/share/nanoserve
for a in tailscaled serve; do
  sed "s|__HOME__|$HOME|g" deploy/com.nanoserve.$a.plist > ~/Library/LaunchAgents/com.nanoserve.$a.plist
done
pkill -x tailscaled; pkill -f "serve.py --public"
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.nanoserve.tailscaled.plist
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.nanoserve.serve.plist
```

The Funnel config persists in tailscaled's state. To turn it off:
`tailscale --socket=$HOME/.local/share/tailscale/tailscaled.sock funnel --https=443 off`.
The README states an uptime number only once a monitor has measured it.
