# Streamlit & Two-Terminal Cloud+Local Split Guide

> **Take this with a healthy grain of salt:** Running a public Streamlit Community Cloud UI connected back to your own Mac/Ubuntu machine over an SSH tunnel is a **clever, powerful, and slightly unusual hybrid trick**. It works surprisingly well right now, **and** it is easy to forget the exact tunnel flags months later—so all Streamlit deployment and two-terminal SSH tunnel instructions live here in `cloud_local_split/guide/` rather than cluttering the main repository `README.md`.

---

## 0. Running & Deploying the Streamlit App (`app.py`)

### A. Plain Local Launch (Simplest for Daily Work on Mac / Ubuntu)
```bash
conda activate rosetta
python -m pip install -r requirements.txt   # one-time (or `pip install streamlit`)
streamlit run app.py
```
Opens `http://localhost:8501` with all 7 local engines active (RDKit, PyRosetta, Psi4, AmberTools, OpenMM, `ncaa_workflow`, Rosetta `molfile_to_params_polymer.py`)—no tunnel needed.

### B. Streamlit Community Cloud Deployment (`share.streamlit.io`)
1. Go to [share.streamlit.io](https://share.streamlit.io) and create an app pointing at:
   - **Repository:** `quantaosun/Rosetta-ncAA-MD-Streamlit`
   - **Branch:** `streamlit`
   - **Main file path:** `app.py`
   - **Python version:** `3.12`
2. Streamlit Cloud installs `requirements.txt` (+ `packages.txt`) and auto-rebuilds whenever `streamlit` is pushed.
3. Standalone on Cloud, `app.py` runs **Cloud Light Mode** (live RDKit preflight + 3D Ace–ncAA–NMe build & conformers + published library browser). To run full PyRosetta, Psi4 QM, AmberTools, and OpenMM from the Cloud UI, follow the **Two-Terminal Split Mode** steps below.

---

## 1. Why This Exists (and When *Not* to Use It)

Free **Streamlit Community Cloud** (`share.streamlit.io`) only runs `pip` packages (`requirements.txt`) inside a ~1–2 GB RAM Linux container:
- **PyRosetta** is license-gated and not on public PyPI (plus `pyrosetta.init()` alone needs ~1.5–2 GB RAM).
- **Psi4** and **AmberTools** (`antechamber`, `parmchk2`, `prepgen`, `tleap`, `py_resp.py`) are Conda-only binaries and Psi4 QM needs ~3 GB RAM per job.

**Split Mode** solves this by splitting responsibilities cleanly:

```text
┌─────────────────────────────────────────────┐
│  Streamlit Community Cloud (app.py)         │
│  • Public web UI from any browser/device    │
│  • Instant RDKit preflight & 2D/3D viewers  │
└──────────────────────┬──────────────────────┘
                       │ HTTPS + Bearer Token
                       ▼
┌─────────────────────────────────────────────┐
│  SSH / HTTPS Tunnel (Terminal 2 on Mac)     │
│  • Pinggy over SSH port 443 (recommended)   │
│  • or named Cloudflare Tunnel / ngrok       │
└──────────────────────┬──────────────────────┘
                       │ http://127.0.0.1:8765
                       ▼
┌─────────────────────────────────────────────┐
│  compute_server.py (Terminal 1 on Mac)      │
│  • Runs inside `conda activate rosetta`     │
│  • Executes ncaa_pipeline.py (Psi4/Amber)   │
│    and run_peptide_bench.py (PyRosetta/MM)  │
│  • Keeps PyRosetta license on your machine  │
└─────────────────────────────────────────────┘
```

### Honest Trade-Offs (Grain of Salt)
| Use **Split Mode** when… | Prefer plain local `streamlit run app.py` when… |
|---|---|
| You want to open/demo the app from your **Streamlit Cloud URL** on any browser or device while your Mac/Ubuntu does the real PyRosetta/Psi4 compute. | You are sitting at your Mac/Ubuntu doing daily work—local `streamlit run app.py` (`localhost:8501`) needs **zero tunnel**, never expires, and is faster. |
| You want to keep your licensed PyRosetta binaries strictly on your own machine instead of packaging them into a third-party cloud server. | You want unattended overnight multi-hour QM queues without worrying about laptop sleep or 60-minute free tunnel sessions. |

---

## 2. Two-Terminal Quick Start (Copy-Paste Recipe)

You need **two terminals** on your Mac or Ubuntu workstation (zero extra Python packages required—both `compute_server.py` and `remote_client.py` use only Python's standard library).

### Terminal 1 — Start the Local Compute Worker
```bash
conda activate rosetta
cd "/path/to/Rosetta-ncAA-MD-Streamlit"
python scripts/ncaa/compute_server.py --port 8765
```
*(Or simply run `bash cloud_local_split/01_start_worker.sh`.)*

It will print a randomly generated **Bearer token** like:
```text
Listening on : http://127.0.0.1:8765
Bearer token : <32-byte-secret-token>
Full local   : True (PyRosetta=True, Psi4=True, Amber=True, OpenMM=True)
```
Leave Terminal 1 running. You can verify the local worker anytime:
```bash
curl -i http://127.0.0.1:8765/health
# Expected: HTTP/1.0 200 OK ... {"status": "ok", "auth_required": true}
```

> **Tip:** To reuse a fixed token across restarts (so you don't have to re-paste it), pass `--token "your-secret"` or set `export NCAA_WORKER_TOKEN="your-secret"`.

---

### Terminal 2 — Open the SSH Tunnel (The Important Part!)

#### Recommended (Verified Live, Zero Install): **Pinggy over SSH Port 443**
Because it runs over standard HTTPS port `443`, it passes cleanly through most VPNs and institutional firewalls where port `22` or Cloudflare's port `7844` fail:

```bash
ssh -p 443 -R0:127.0.0.1:8765 a.pinggy.io
```
*(Or simply run `bash cloud_local_split/02_start_tunnel_pinggy.sh`.)*

- If prompted to accept the host key, type `yes`.
- If prompted for a password, press **Enter**.
- Pinggy prints two HTTPS URLs, e.g.:
  ```text
  https://xxxxx-xxx-xxx-xxx-xx.free.pinggy.net
  https://xxxxx-xxx-xxx-xxx-xx.run.pinggy-free.link
  ```

**Always verify the public tunnel URL with `curl -i` before pasting into Streamlit Cloud:**
```bash
curl -i https://xxxxx-xxx-xxx-xxx-xx.free.pinggy.net/health
```
You should immediately see:
```text
HTTP/1.0 200 OK
Server: RosettaLocalWorker/1.0 Python/3.12.16
...
{"status": "ok", "auth_required": true}
```

---

### Step 3 — Connect in Streamlit Community Cloud

1. Open your Streamlit Community Cloud app (`app.py`, branch `streamlit`).
2. In the left sidebar, open **🌐 Remote Compute Backend (Split Mode)**.
3. Paste:
   - **Worker URL:** `https://xxxxx-xxx-xxx-xxx-xx.free.pinggy.net` (the verified URL from Terminal 2)
   - **Bearer Token:** the token printed in Terminal 1
4. Click **🔌 Test / Refresh Worker**.
5. Confirm the green banner **`🌐 REMOTE COMPUTE WORKER ACTIVE`** with `✓ PyRosetta`, `✓ Psi4 QM`, `✓ AmberTools`, `✓ OpenMM`.

Now both **⚗️ ncAA Parameterization Workbench (Tab 2)** and **🧬 PyRosetta Peptide & Macrocycle Bench** execute live on your Mac/Ubuntu!

---

## 3. Tunnel Options Compared (Lessons Learned)

| Tunnel | Command | Pros | Gotchas / Watch Out For |
|---|---|---|---|
| **Pinggy (SSH port 443)** ⭐ | `ssh -p 443 -R0:127.0.0.1:8765 a.pinggy.io` | Zero install (built-in `ssh`), bypasses port 22/7844 blocks, instant DNS, no artificial throttling, verified live with `RosettaLocalWorker`. | Free tier sessions expire after **60 minutes** (just restart Terminal 2 and paste the new URL—running jobs stay alive in Terminal 1!). |
| **Cloudflare Quick Tunnel** | `cloudflared tunnel --protocol http2 --url http://127.0.0.1:8765` | Free, no account required. | Anonymous `trycloudflare.com` frequently hits **`429` rate limits** on shared/VPN IPs, requires port `7844` (blocked on many networks), and new subdomains can take 15–60s to resolve (`Errno -2`). |
| **Cloudflare Named Tunnel** (best permanent) | `cloudflared tunnel run <name>` | Permanent custom URL, no `429`, no 60-min timeout. Works great with Streamlit Cloud Secrets (`NCAA_BACKEND_URL` / `NCAA_BACKEND_TOKEN`). | Requires a free Cloudflare account + domain + one-time Zero Trust setup. |
| **`localhost.run` (SSH port 22)** | `ssh -R 80:127.0.0.1:8765 nokey@localhost.run` | Zero install. | Free anonymous tier **artificially slows requests by 19–41s** and rotates subdomains, causing HTTP timeouts in Streamlit Cloud. Not recommended unless paid/keyed. |
| **`ngrok`** | `ngrok http 8765` | Fast, stable static free domain. | Requires free account signup + `ngrok` install. |

---

## 4. Long Psi4 QM Runs & Reconnecting After Tunnel Timeout

If you start a long multi-conformer Psi4 QM + PyRESP job and your free 60-minute Pinggy tunnel disconnects:
1. **Your job does NOT die!** It keeps running inside `compute_server.py` (Terminal 1) on your Mac/Ubuntu.
2. Re-run `ssh -p 443 -R0:127.0.0.1:8765 a.pinggy.io` in Terminal 2 to get a fresh URL.
3. Paste the new URL into Streamlit Cloud's sidebar (keep the **same Bearer token** from Terminal 1) and click **🔌 Test / Refresh Worker**.
4. In **Tab 2 (`Full 8-Stage Pipeline`)**, click **🔄 Refresh Worker Job History** and select your job ID to view logs, inspect results, or download the `.zip` bundle.

*(Make sure your Mac does not go to sleep during long QM runs—e.g. `caffeinate -i` in Terminal 1.)*

---

## 5. Optional: Save Permanent URL in Streamlit Cloud Secrets

If you set up a permanent tunnel URL (e.g., named Cloudflare Tunnel), you can save both values once in **Streamlit Cloud → App Settings → Secrets**:

```toml
NCAA_BACKEND_URL = "https://ncaa-worker.yourdomain.com"
NCAA_BACKEND_TOKEN = "your-long-random-token"
```

`app.py` reads these automatically on startup so you never have to paste them manually.

---

## 6. Security Notes

- **Auth:** Every endpoint except `/health` requires `Authorization: Bearer <token>` verified with constant-time `hmac.compare_digest`.
- **No arbitrary commands or paths:** The worker never accepts raw shell commands or client file paths. Tags must match `^[A-Z0-9]{3}$`, stages/protecting groups/basis sets are strictly allowlisted, and all job files are confined to `~/ncaa_work/_remote_jobs/<job_id>`.
- **Repo protection:** Remote `publish` into `params/ncaa/` is **disabled by default** (only enabled if you explicitly launch `compute_server.py --allow-publish`).
- **Instant kill switch:** Closing Terminal 2 (`Ctrl+C`) immediately shuts off all external access to your machine.

---

## 7. Troubleshooting Cheat Sheet

| Symptom | Cause | Fix |
|---|---|---|
| `quick tunnel provisioning failed with status 429` | Cloudflare rate-limiting anonymous quick tunnels on your IP/VPN. | Switch IP/VPN or use Pinggy (`ssh -p 443 -R0:127.0.0.1:8765 a.pinggy.io`). |
| `[Errno -2] Name or service not known` | Brand-new `trycloudflare.com` DNS hasn't propagated or is blocked on your network. | Wait 30s and test `curl -i https://<URL>/health`; if still failing, switch to Pinggy over port 443. |
| `curl -s https://.../health` prints nothing | `-s` hides errors; tunnel likely failed to register (`ip=198.41.200.x` port 7844 blocked). | Use `curl -i` (not `-s`), confirm `curl -i http://127.0.0.1:8765/health` works, then use Pinggy over port 443. |
| `requests to your tunnel have been slowed by 41 seconds` | `localhost.run` free `nokey` throttling. | Switch to Pinggy (`ssh -p 443 -R0:127.0.0.1:8765 a.pinggy.io`). |
| `HTTP 401` / `HTTP 403 Invalid Bearer token` | Token mismatch or trailing space. | Copy the exact Bearer token printed by Terminal 1 (`compute_server.py`). |

---

## Files Involved
- Worker server: [`scripts/ncaa/compute_server.py`](../../scripts/ncaa/compute_server.py)
- HTTP client: [`scripts/ncaa/remote_client.py`](../../scripts/ncaa/remote_client.py)
- Streamlit UI: [`app.py`](../../app.py)
- Launcher helpers (run in numeric order): [`01_start_worker.sh`](../01_start_worker.sh) (Terminal 1), [`02_start_tunnel_pinggy.sh`](../02_start_tunnel_pinggy.sh) (Terminal 2)

---

## Fixing the 60-Minute Worker URL Timeout

Free Pinggy tunnels expire after **~60 minutes** and rotate to a new random URL.

### 1. Zero Lost Work — Seamless Reconnect (Free Pinggy)
Your local **Terminal 1** (`compute_server.py`) keeps running your Psi4 QM / FlexPepDock / OpenMM job uninterrupted even when the tunnel drops:
1. Run Terminal 2 with auto-reopen: `bash cloud_local_split/02_start_tunnel_pinggy.sh 8765 --loop`
2. Paste the new `https://<new-id>.free.pinggy.net` URL into **Worker URL** in the Streamlit sidebar and click **🔌 Test / Refresh Worker**.
3. The live job monitor automatically reconnects to the **same running `job_id`** with zero lost progress.

### 2. Permanent Zero-Timeout Alternatives (Recommended for Multi-Hour QM/MD)
| Option | Cost | Timeout? | Setup |
| :--- | :--- | :--- | :--- |
| **Tailscale Funnel** | Free | **Never** (fixed `https://<machine>.ts.net` URL) | Install [Tailscale](https://tailscale.com), enable Funnel in admin ACLs, run `tailscale funnel 8765` |
| **Named Cloudflare Tunnel** | Free (with Cloudflare account + domain) | **Never** (fixed custom subdomain) | `cloudflared tunnel login` → `cloudflared tunnel create ncaa-worker` → route DNS to `http://127.0.0.1:8765` |
| **Pinggy Pro** | Paid | **Never** (persistent subdomain) | Use your Pinggy token in the SSH username |
