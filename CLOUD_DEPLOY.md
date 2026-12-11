# Cloud deploy guide: gesture recognition service on Google Cloud

How the recognition service was built, deployed, and benchmarked on Google Cloud. Placeholders in angle brackets (`<API_KEY>`, `<SERVICE_IP>`) must be filled in. Never commit the real API key.

## What was deployed

| Item | Value |
| --- | --- |
| Service | FastAPI app in `service/`, packaged by the `Dockerfile` |
| Machine | e2-standard-4 (4 vCPUs, 16 GB), Ubuntu 22.04, 10 GB disk |
| Zone | us-east4-a (Northern Virginia) |
| Price | $0.15094164 per hour (Google pricing page, us-east4, default rate) |
| Port | 8080 (HTTP), protected by an `X-API-Key` header |

## 1. Create the VM with a startup script

The startup script installs Docker, clones the repo, builds the image and starts the container. Run in Cloud Shell:

```bash
cat > startup.sh << 'EOF'
#!/bin/bash
apt-get update
apt-get install -y docker.io git
git clone https://github.com/Anusha3002/sigyl-CloudnML.git /opt/app
cd /opt/app
docker build -t gesture-service .
docker run -d -p 8080:8080 -e API_KEY=<API_KEY> --restart unless-stopped gesture-service
EOF

gcloud compute instances create gesture-cpu --zone us-east4-a --machine-type e2-standard-4 \
  --image-family ubuntu-2204-lts --image-project ubuntu-os-cloud --tags gesture-service \
  --metadata-from-file startup-script=startup.sh

gcloud compute firewall-rules create allow-gesture-8080 --allow tcp:8080 --target-tags gesture-service
```

Wait 5 to 8 minutes for the build, then check:

```bash
curl http://<SERVICE_IP>:8080/health
```

Expected: `{"status":"ok", ... "model_present":true ...}`.

Note: the firewall rule above allows port 8080 from any address. The API key is the only protection, and traffic is plain HTTP. Delete the instance when finished.

## 2. Dockerfile fix

The first container crashed on the first frame request with `OSError: libEGL.so.1: cannot open shared object file`. MediaPipe's hand model needs a few system libraries the slim image lacks. The fix, now in the repo's `Dockerfile`, is this line right after `FROM`:

```dockerfile
RUN apt-get update && apt-get install -y --no-install-recommends libegl1 libgles2 libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
```

To diagnose a similar crash, run this on the VM:

```bash
sudo docker logs --tail 80 $(sudo docker ps -q | head -1)
```

## 3. Run the benchmarks (from a laptop)

Replay the same recorded clip in both modes. Each command does one warm-up run and three measured runs and writes `results/<label>.csv`.

```bash
python -m bench.run_bench --label anjali_to_gcp-cpu --mode remote_frames \
  --video clips/draw_guided2.mp4 --url http://<SERVICE_IP>:8080 --api-key <API_KEY> \
  --expect Heart,Quake,Buckler,Shield --jpeg-quality 80 --note "e2-standard-4, us-east4-a"

python -m bench.run_bench --label anjali_to_gcp-cpu --mode remote_landmarks \
  --video clips/draw_guided2.mp4 --url http://<SERVICE_IP>:8080 --api-key <API_KEY> \
  --expect Heart,Quake,Buckler,Shield --note "e2-standard-4, us-east4-a"

python -m bench.run_bench --label anjali_mac_local --mode local \
  --video clips/draw_guided2.mp4 --expect Heart,Quake,Buckler,Shield \
  --jpeg-quality 80 --note "local baseline"

python -m bench.summarize --plots --price anjali_to_gcp-cpu=0.15094164
```

## 4. Load tests

Two senders were used. A laptop on wifi was the first sender, but it limited the test before the VM did (VM CPU peaked at about 21%). A second VM in the same zone avoided that:

```bash
gcloud compute instances create loadgen --zone us-east4-a --machine-type e2-standard-8 \
  --image-family ubuntu-2404-lts-amd64 --image-project ubuntu-os-cloud
gcloud compute ssh loadgen --zone us-east4-a
```

Then, on `loadgen`:

```bash
sudo apt-get update && sudo apt-get install -y git python3-venv python3-pip
git clone https://github.com/Anusha3002/sigyl-CloudnML.git && cd sigyl-CloudnML
bash scripts/setup_linux.sh && source .venv/bin/activate

python -m bench.loadtest --url http://<SERVICE_INTERNAL_IP>:8080 --label gcp-cpu-loadgen \
  --players 8,16,24,32 --seconds 30 --api-key <API_KEY>

python -m bench.loadtest --url http://<SERVICE_INTERNAL_IP>:8080 --label gcp-cpu-loadgen-frames \
  --mode frames --video clips/draw_guided2.mp4 --players 1,2,4,8 --seconds 30 --api-key <API_KEY>
```

Copy the result CSVs off the VM (`gcloud compute scp` from Cloud Shell) before deleting it, then:

```bash
gcloud compute instances delete loadgen --zone us-east4-a
```

## 5. GPU attempt

Quota for one GPU was approved. g2-standard-4 (NVIDIA L4) was out of stock in us-east4-a and us-east4-c. A T4 on n1-standard-4 was available in us-east4-c:

```bash
gcloud compute instances create gesture-gpu --zone us-east4-c --machine-type n1-standard-4 \
  --accelerator type=nvidia-tesla-t4,count=1 --maintenance-policy TERMINATE \
  --boot-disk-size 60GB --image-family ubuntu-2204-lts --image-project ubuntu-os-cloud \
  --tags gesture-service --metadata-from-file startup-script=startup.sh
```

Then, on the VM:

```bash
sudo apt-get install -y ubuntu-drivers-common && sudo ubuntu-drivers autoinstall && sudo reboot
nvidia-smi
```

The container was started without GPU access (no `--gpus` option), so the T4 sat idle. The hourly price of this machine was not recorded.

## 6. Results summary (clip `draw_guided2.mp4`, 100% accuracy everywhere)

| Setup (sender: Anjali's MacBook, M1) | Speed | Data sent per frame |
| --- | --- | --- |
| Local, all on the Mac | 80.6 fps | none |
| Cloud CPU, landmarks | 27.0 fps | 0.65 KB |
| Cloud CPU, frames | 15.6 fps | 40.4 KB |
| Cloud GPU (T4, unused), frames | about 15 to 16 fps | 40.4 KB |

Median server-side hand detection in frames mode: 16.8 ms (CPU VM) vs 15.8 ms (T4 VM). The difference is within noise, and the two machines also have different CPU types.

Load tests from the second VM (same zone):

| Mode | Result |
| --- | --- |
| Landmarks | Keeps up at 8 and 16 players (about 1.5% late). Falls behind at 24 and 32 (about 60% late). |
| Frames | Keeps up at 1 player. Falls behind at 2, 4 and 8. |

Rough VM-only cost per player-hour at $0.151/hour: about $0.009 at 16 landmarks players, about $0.151 at 1 frames player. This excludes disk and network charges.

Caveats: cloud numbers were measured from one laptop over wifi to a VM in Virginia; landmarks mode includes hand detection running on that laptop; the service runs a single worker process, which may limit how many cores it uses.

## 7. Cleaning up and costs

- Stop the VM when not testing: `gcloud compute instances stop gesture-cpu --zone us-east4-a`. The external IP changes on restart.
- Delete test VMs when done: `gcloud compute instances delete <name> --zone <zone>`. Run this from Cloud Shell or a laptop, not from inside the VM itself.
- Set a budget alert before creating anything.

## Troubleshooting seen

| Problem | Cause and fix |
| --- | --- |
| 500 on `/recognize/frame`, `libEGL.so.1` in the container log | Missing system libraries. Use the Dockerfile fix in section 2. |
| `Request had insufficient authentication scopes` | `gcloud compute ssh/delete` was run from inside a VM. Run it from Cloud Shell. |
| `ZONE_RESOURCE_POOL_EXHAUSTED` / `STOCKOUT` | No GPUs free in that zone. Try another zone or GPU type. |
| Read timed out right after a restart | The container is still loading the model. Wait and retry `/health`. |
| Cloud Shell disconnects when idle | Reconnect and rerun the command. Results are written when a test finishes. |

## AI assistance

An AI assistant (Claude) was used to explain the project and suggest commands step by step. Each step was run by hand, and its output (logs, benchmark tables, `nvidia-smi`, the load test tables) was read and compared against the CSV files before being reported.
