# Chapter 1: Introduction to Containers and Kubernetes

> **Part 1 — Foundations** | Estimated time: 3–4 hours | Level: Beginner

## What you will learn

By the end of this chapter you will be able to:

- Explain why containers exist and how they differ from virtual machines
- Describe the Linux kernel features that make containers possible
- Build, run, inspect, and push a Docker image
- Write efficient Dockerfiles (multi-stage builds, non-root users, caching)
- Explain what problems Kubernetes solves and why "just Docker" isn't enough at scale
- Name the major pieces of the Kubernetes ecosystem and the CNCF landscape

## Prerequisites

- A laptop with Linux, macOS, or Windows (WSL2 recommended on Windows)
- Basic command-line skills (`cd`, `ls`, `cat`, `curl`)
- Ability to edit text files
- Docker installed (covered in Section 1.7)

---

## 1.1 Why Containers?

### The problem: "It works on my machine"

Software depends on much more than your code: the OS version, system libraries, language runtime, configuration, and environment variables. When any of these differ between a developer laptop, a test server, and production, applications break in confusing ways.

Historically there were two ways to deal with this:

1. **Dedicated physical servers per app.** Safe, but wasteful. Servers often sat at 10–15% utilization.
2. **Virtual machines.** Better utilization, but each VM carries a full guest operating system, making them heavy and slow to start.

### The container idea

A **container** packages an application together with everything it needs to run (code, runtime, libraries, settings) into a single portable unit, while sharing the host operating system's kernel.

Key benefits:

| Benefit | Explanation |
|---|---|
| **Portability** | Same image runs on a laptop, a data center, or any cloud |
| **Consistency** | Dev, test, and prod run identical environments |
| **Lightweight** | Megabytes instead of gigabytes; starts in milliseconds to seconds |
| **Density** | Many containers per host, better hardware utilization |
| **Isolation** | Processes, filesystems, and networks are separated |
| **Speed of delivery** | Fits CI/CD pipelines; immutable artifacts |

---

## 1.2 Virtual Machines vs Containers

```
   Virtual Machines                         Containers
┌───────┐ ┌───────┐ ┌───────┐        ┌───────┐ ┌───────┐ ┌───────┐
│ App A │ │ App B │ │ App C │        │ App A │ │ App B │ │ App C │
├───────┤ ├───────┤ ├───────┤        ├───────┤ ├───────┤ ├───────┤
│ Libs  │ │ Libs  │ │ Libs  │        │ Libs  │ │ Libs  │ │ Libs  │
├───────┤ ├───────┤ ├───────┤        └───┬───┘ └───┬───┘ └───┬───┘
│Guest  │ │Guest  │ │Guest  │        ┌───┴─────────┴─────────┴───┐
│  OS   │ │  OS   │ │  OS   │        │   Container Runtime       │
└───┬───┘ └───┬───┘ └───┬───┘        ├───────────────────────────┤
┌───┴─────────┴─────────┴───┐        │   Host OS (shared kernel) │
│        Hypervisor         │        ├───────────────────────────┤
├───────────────────────────┤        │      Hardware             │
│        Host OS / HW       │        └───────────────────────────┘
└───────────────────────────┘
```

| Aspect | Virtual Machine | Container |
|---|---|---|
| Isolation level | Hardware-level (own kernel) | Process-level (shared kernel) |
| Size | GBs | MBs (often tens of MB) |
| Startup time | Tens of seconds to minutes | Milliseconds to seconds |
| Overhead | High (full OS per VM) | Low |
| Security boundary | Stronger | Weaker by default (needs hardening; see Chapter 18) |
| OS flexibility | Any OS per VM | Must be compatible with host kernel (Linux containers need a Linux kernel) |
| Best for | Strong isolation, different OSes, legacy apps | Microservices, cloud-native apps, CI/CD |

> **Note:** Containers and VMs are not mutually exclusive. In the cloud, containers commonly run *inside* VMs (each Kubernetes node is usually a VM).

> **macOS/Windows note:** Linux containers need a Linux kernel. Docker Desktop runs a small hidden Linux VM to provide one.

---

## 1.3 How Containers Work Under the Hood

A container is **not** a special kernel object. It is an ordinary Linux process (or group of processes) that is restricted using kernel features:

### 1.3.1 Namespaces: what a process can *see*

Namespaces give a process its own isolated view of a system resource.

| Namespace | Isolates |
|---|---|
| `pid` | Process IDs (the container sees itself as PID 1) |
| `net` | Network interfaces, routing tables, ports |
| `mnt` | Filesystem mount points |
| `uts` | Hostname and domain name |
| `ipc` | Inter-process communication (shared memory, queues) |
| `user` | User and group IDs (root inside ≠ root outside) |
| `cgroup` | View of the cgroup hierarchy |

### 1.3.2 Control groups (cgroups): what a process can *use*

cgroups limit and account for resource usage: CPU, memory, disk I/O, number of processes. This is what later becomes **resource requests and limits** in Kubernetes.

### 1.3.3 Union (layered) filesystems

Images are built from **read-only layers** stacked on top of each other (using OverlayFS). When a container starts, a thin **writable layer** is added on top. Layers are shared between images, saving disk space and download time.

```
┌─────────────────────────┐
│ Writable container layer│  ← disappears when container is removed
├─────────────────────────┤
│ Layer 4: COPY app code  │  ┐
│ Layer 3: pip install    │  │ read-only image layers
│ Layer 2: install python │  │ (shared and cached)
│ Layer 1: base OS files  │  ┘
└─────────────────────────┘
```

### 1.3.4 Putting it together

```
Container = Process + Namespaces (isolation) + cgroups (limits) + Layered filesystem (rootfs)
```

### 1.3.5 The container ecosystem and standards

- **OCI (Open Container Initiative):** standards for image format and runtime
- **Docker Engine:** popular tool for building and running containers
- **containerd:** industry-standard container runtime (originally from Docker); what most Kubernetes clusters use today
- **runc:** low-level OCI runtime that actually creates the container
- **CRI-O:** a Kubernetes-focused runtime
- **Podman / Buildah:** daemonless alternatives for running and building containers

---

## 1.4 Docker Refresher

### 1.4.1 Core concepts

| Concept | Description |
|---|---|
| **Image** | Read-only template containing app + dependencies + metadata |
| **Container** | A running (or stopped) instance of an image |
| **Dockerfile** | Text file with instructions to build an image |
| **Registry** | Storage/distribution service for images (Docker Hub, GHCR, ECR, GCR, ACR, Quay) |
| **Repository** | A collection of related images (different tags) in a registry |
| **Tag** | A label for an image version, e.g. `nginx:1.27` |
| **Digest** | Immutable content hash, e.g. `nginx@sha256:...` |
| **Volume** | Persistent storage that outlives a container |
| **Network** | Virtual network connecting containers |

### 1.4.2 Image naming

```
[registry-host[:port]/][namespace/]repository[:tag|@digest]

docker.io/library/nginx:1.27        ← fully qualified
nginx                               ← short form (same as docker.io/library/nginx:latest)
ghcr.io/myuser/myapp:v1.0.3
123456789012.dkr.ecr.us-east-1.amazonaws.com/api:2024-05-01
```

> **Best practice:** Avoid the `latest` tag in production. It is mutable and makes deployments non-reproducible. Use explicit version tags or digests.

### 1.4.3 Container lifecycle

```
   create ──► start ──► running ──► stop ──► stopped ──► rm ──► (gone)
                          │  ▲
                          ▼  │
                        pause/unpause
```

### 1.4.4 Dockerfile instructions you must know

| Instruction | Purpose |
|---|---|
| `FROM` | Base image (starting layer) |
| `WORKDIR` | Set working directory |
| `COPY` / `ADD` | Copy files into the image (prefer `COPY`) |
| `RUN` | Execute a command at build time (creates a layer) |
| `ENV` | Set environment variables |
| `ARG` | Build-time variable |
| `EXPOSE` | Documents the port the app listens on (does not publish it) |
| `USER` | Run subsequent commands and the container as this user |
| `ENTRYPOINT` | The main executable |
| `CMD` | Default arguments (or command) — overridable at run time |
| `HEALTHCHECK` | How Docker checks container health |
| `LABEL` | Metadata |

**ENTRYPOINT vs CMD:**

```dockerfile
ENTRYPOINT ["python", "app.py"]   # fixed executable
CMD ["--port", "8080"]            # default args; `docker run img --port 9000` overrides only these
```

**Shell form vs exec form:**

```dockerfile
CMD python app.py          # shell form: runs via /bin/sh -c (PID 1 is the shell!)
CMD ["python", "app.py"]   # exec form: app is PID 1, receives signals correctly ✔
```

---

## 1.5 Why Docker Alone Isn't Enough: The Case for Kubernetes

Running a few containers with `docker run` is easy. Running **hundreds of containers across many machines in production** raises hard questions:

| Question | What you need |
|---|---|
| A container crashes at 3 AM. Who restarts it? | **Self-healing** |
| A whole server dies. Who moves its containers elsewhere? | **Rescheduling** |
| Traffic spikes 10x. How do you add capacity automatically? | **Autoscaling** |
| How do you deploy version 2 without downtime? | **Rolling updates and rollbacks** |
| How does service A find service B when IPs keep changing? | **Service discovery and load balancing** |
| Where do you keep passwords and config separately from images? | **Config and secret management** |
| How do containers on different hosts talk to each other? | **Cluster networking** |
| Where does persistent data live when containers move? | **Storage orchestration** |
| Which machine has enough CPU/RAM to run this container? | **Scheduling / bin packing** |
| Who is allowed to do what in the system? | **Access control (RBAC)** |

This is the job of a **container orchestrator**, and Kubernetes is the dominant one.

### What is Kubernetes?

> **Kubernetes (K8s)** is an open-source platform for automating deployment, scaling, and management of containerized applications across a cluster of machines.

You describe the **desired state** ("I want 3 replicas of this app, version 2.1, reachable on port 80"), and Kubernetes continuously works to make the **actual state** match it. This is called a **control loop** or **reconciliation loop** and is the single most important idea in Kubernetes.

```
           ┌──────────────────────────────┐
           │    Desired state (YAML)      │
           │  "3 replicas of web:2.1"     │
           └──────────────┬───────────────┘
                          │  compare
                          ▼
       ┌───────────► Controller ◄──────────────┐
       │                  │                    │
   observe            take action          observe
       │                  ▼                    │
       │        Create / delete / update       │
       │                  │                    │
       └──────────  Actual state  ─────────────┘
                  "2 replicas running" → start 1 more
```

### Kubernetes in one paragraph

A Kubernetes **cluster** consists of a **control plane** (the brain: API server, scheduler, controllers, etcd) and **worker nodes** (machines that run your containers, grouped into **Pods**). You interact with the cluster through the API, usually with the `kubectl` command-line tool, by submitting declarative YAML manifests. (Architecture is covered in detail in Chapter 2.)

### What Kubernetes is NOT

- Not a PaaS: it doesn't build your code or provide a full developer platform out of the box
- Not a CI/CD system (though it integrates with them)
- Not a replacement for good application design (your app still needs to handle failures)
- Not always necessary: for a single small app, simpler options (a VM, Docker Compose, a managed container service, or a PaaS) may be a better fit

### When should you use Kubernetes?

**Good fit:** many services, frequent deployments, need for scaling/high availability, multi-cloud or hybrid strategy, platform teams.
**Probably overkill:** one or two small apps, tiny team with no operations capacity, static websites, simple cron scripts.

---

## 1.6 A Short History and the Ecosystem

### Timeline

| Year | Event |
|---|---|
| ~2003–2004 | Google begins building **Borg**, an internal cluster manager |
| 2013 | Docker is released and popularizes containers |
| 2014 | Google open-sources **Kubernetes**, built on lessons from Borg and Omega |
| 2015 | Kubernetes 1.0 released; **CNCF** (Cloud Native Computing Foundation) created and Kubernetes donated to it |
| 2017–2018 | Major cloud providers ship managed Kubernetes (EKS, GKE, AKS); Kubernetes becomes the de facto standard; graduates from CNCF |
| 2022 | Built-in Docker Engine support (`dockershim`) removed in v1.24; runtimes such as containerd and CRI-O are used instead (Docker-built images still work) |
| Today | New minor versions roughly every four months; large ecosystem of tools |

> The name comes from the Greek word for *helmsman/pilot*. **K8s** = "K" + 8 letters + "s".

### The CNCF landscape (categories to know)

| Category | Examples |
|---|---|
| Container runtime | containerd, CRI-O |
| Networking (CNI) | Calico, Cilium, Flannel |
| Ingress / Gateway | NGINX, Traefik, Envoy, Gateway API |
| Service mesh | Istio, Linkerd |
| Storage (CSI) | Rook/Ceph, Longhorn, cloud CSI drivers |
| Packaging | Helm, Kustomize |
| GitOps / CD | Argo CD, Flux |
| Monitoring | Prometheus, Grafana |
| Logging | Fluent Bit, Loki |
| Tracing | OpenTelemetry, Jaeger |
| Security / policy | Falco, OPA Gatekeeper, Kyverno |
| Registries | Harbor |
| Local dev clusters | minikube, kind, k3d |
| Managed services | EKS, GKE, AKS, DigitalOcean, Linode |

You do **not** need to learn all of these now. This course introduces them step by step.

### Kubernetes vs other orchestrators

| Tool | Notes |
|---|---|
| **Docker Compose** | Single-host multi-container apps; great for local dev |
| **Docker Swarm** | Simpler orchestrator; much smaller ecosystem today |
| **HashiCorp Nomad** | Flexible scheduler; simpler than Kubernetes; also runs non-container workloads |
| **AWS ECS / Fargate** | AWS-specific, simpler; less portable |
| **Kubernetes** | Most powerful and widely adopted; steeper learning curve |

---

## 1.7 Hands-On Lab: Docker in Practice

> Commands assume a Linux/macOS shell. On Windows, use WSL2 or PowerShell (small syntax differences noted where they matter).

### Lab 1.7.1 — Install Docker and verify

**Install options**

- **Docker Desktop** (macOS, Windows, Linux): <https://docs.docker.com/get-docker/>
- **Ubuntu (Docker Engine)**: follow the official "Install Docker Engine on Ubuntu" guide, then optionally run Docker without `sudo`:

```bash
sudo usermod -aG docker $USER
newgrp docker
```

**Verify**

```bash
docker version
docker info
docker run hello-world
```

Expected: a "Hello from Docker!" message. This confirms the client, daemon, image pull, and container start all work.

---

### Lab 1.7.2 — Run your first real container

```bash
# Run nginx in the background, mapping host port 8080 to container port 80
docker run -d --name web -p 8080:80 nginx:1.27

# Confirm it's running
docker ps

# Test it
curl http://localhost:8080

# View logs
docker logs web
docker logs -f web          # follow (Ctrl+C to stop following)

# Run a command inside the container
docker exec -it web bash    # try: ls /usr/share/nginx/html ; exit

# Inspect metadata (IP, mounts, env, etc.)
docker inspect web

# Stop and remove
docker stop web
docker rm web
```

**Understand the flags**

| Flag | Meaning |
|---|---|
| `-d` | Detached (background) |
| `--name` | Give the container a friendly name |
| `-p host:container` | Publish a port |
| `-it` | Interactive terminal |
| `--rm` | Remove the container automatically when it exits |
| `-e KEY=VALUE` | Set an environment variable |
| `-v` | Mount a volume or bind mount |

---

### Lab 1.7.3 — See the isolation for yourself

**PID namespace**

```bash
# Inside a container, the process tree is tiny and the main process is PID 1
docker run --rm alpine ps aux

# On the host, the same processes have different (larger) PIDs
docker run -d --name sleeper alpine sleep 300
docker top sleeper                       # host PIDs
docker exec sleeper ps aux               # container PIDs
docker rm -f sleeper
```

**Hostname (UTS namespace)**

```bash
docker run --rm alpine hostname
hostname                                  # different from above
```

**Filesystem isolation**

```bash
docker run --rm alpine ls /               # only the image's filesystem
```

**(Linux only, optional) Create a namespace without Docker**

```bash
sudo unshare --pid --fork --mount-proc bash
ps aux        # you only see this bash and ps
exit
```

---

### Lab 1.7.4 — Resource limits (cgroups)

```bash
# Limit memory to 100 MB and CPU to half a core
docker run -d --name limited --memory=100m --cpus=0.5 nginx:1.27

# See live usage vs limits
docker stats --no-stream limited

# Verify the limit was applied
docker inspect limited --format '{{.HostConfig.Memory}} {{.HostConfig.NanoCpus}}'

docker rm -f limited
```

**Trigger an out-of-memory kill (safe demo)**

```bash
# Try to allocate ~300 MB in a container capped at 50 MB
docker run --rm --memory=50m python:3.12-slim \
  python -c "x = bytearray(300 * 1024 * 1024); print('allocated')"
echo "exit code: $?"      # 137 = killed by SIGKILL (OOM)
```

> **Why this matters:** In Kubernetes you will see `OOMKilled` and exit code `137` regularly. Now you know where they come from.

---

### Lab 1.7.5 — Images and layers

```bash
docker pull python:3.12-slim
docker images
docker history python:3.12-slim          # see every layer and its size
docker image inspect python:3.12-slim    # full metadata

# Compare sizes of different base images
docker pull python:3.12
docker pull python:3.12-alpine
docker images python
```

Notice the size differences between `python:3.12`, `python:3.12-slim`, and `python:3.12-alpine`.

> **Trade-off:** Alpine is tiny but uses `musl` libc instead of `glibc`, which can cause compatibility problems for some Python/native packages. `-slim` (Debian-based) is often a good balance.

---

### Lab 1.7.6 — Build your own image

Create a project folder:

```bash
mkdir -p ~/k8s-course/ch01-app && cd ~/k8s-course/ch01-app
```

**`app.py`**

```python
import os
import socket
from flask import Flask, jsonify

app = Flask(__name__)
VERSION = os.getenv("APP_VERSION", "1.0.0")

@app.route("/")
def index():
    return jsonify(
        message="Hello from my first container!",
        hostname=socket.gethostname(),
        version=VERSION,
    )

@app.route("/healthz")
def healthz():
    return "ok", 200

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "8080")))
```

**`requirements.txt`**

```
flask==3.0.3
```

**`Dockerfile`**

```dockerfile
FROM python:3.12-slim

# Don't write .pyc files, and don't buffer stdout/stderr
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Copy dependency list first to leverage Docker layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Then copy application code
COPY app.py .

# Run as a non-root user
RUN useradd --create-home appuser
USER appuser

EXPOSE 8080
CMD ["python", "app.py"]
```

**`.dockerignore`**

```
__pycache__/
*.pyc
.git
.env
*.md
```

**Build and run**

```bash
docker build -t myapp:1.0 .
docker images myapp

docker run -d --name myapp -p 8080:8080 myapp:1.0
curl http://localhost:8080
curl http://localhost:8080/healthz

# Override configuration with environment variables
docker rm -f myapp
docker run -d --name myapp -p 9090:9090 -e PORT=9090 -e APP_VERSION=1.0.1 myapp:1.0
curl http://localhost:9090

docker rm -f myapp
```

**Prove layer caching works**

```bash
# Change only app.py (add a comment), then rebuild
echo "# tweak" >> app.py
docker build -t myapp:1.1 .
```

Look at the output: the `pip install` step should say `CACHED`. Now modify `requirements.txt` and rebuild — the install step re-runs. *This is why we copy `requirements.txt` before the app code.*

---

### Lab 1.7.7 — Multi-stage builds (small, secure images)

Multi-stage builds separate the **build environment** from the **runtime environment**, so compilers and build tools do not ship to production.

```bash
mkdir -p ~/k8s-course/ch01-go && cd ~/k8s-course/ch01-go
```

**`main.go`**

```go
package main

import (
	"fmt"
	"net/http"
	"os"
)

func main() {
	host, _ := os.Hostname()
	http.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {
		fmt.Fprintf(w, "Hello from Go, served by %s\n", host)
	})
	http.ListenAndServe(":8080", nil)
}
```

**`go.mod`**

```
module hello

go 1.22
```

**`Dockerfile`**

```dockerfile
# ---- Stage 1: build ----
FROM golang:1.22 AS builder
WORKDIR /src
COPY go.mod main.go ./
RUN CGO_ENABLED=0 go build -o /out/hello .

# ---- Stage 2: runtime ----
FROM gcr.io/distroless/static-debian12:nonroot
COPY --from=builder /out/hello /hello
EXPOSE 8080
ENTRYPOINT ["/hello"]
```

```bash
docker build -t hello-go:1.0 .
docker images | grep -E "hello-go|golang"     # compare sizes: a few MB vs ~800 MB
docker run --rm -p 8081:8080 hello-go:1.0 &
curl http://localhost:8081
```

Stop it afterwards with `docker ps` then `docker stop <id>`.

> **Try this:** `docker run --rm -it hello-go:1.0 sh` fails, because the distroless image contains no shell. Smaller attack surface, but harder to debug (Kubernetes has ephemeral debug containers for this; see Chapter 27).

---

### Lab 1.7.8 — Volumes and persistence

Container filesystems are **ephemeral**. Data written inside a container is lost when it is removed.

```bash
# Demonstrate data loss
docker run --name tmp1 alpine sh -c 'echo "hello" > /data.txt; cat /data.txt'
docker rm tmp1
docker run --rm alpine cat /data.txt        # fails: file is gone
```

**Named volume**

```bash
docker volume create mydata
docker run --rm -v mydata:/data alpine sh -c 'echo "persisted" > /data/file.txt'
docker run --rm -v mydata:/data alpine cat /data/file.txt     # still there ✔

docker volume ls
docker volume inspect mydata
docker volume rm mydata
```

**Bind mount** (map a host folder into the container)

```bash
mkdir -p ~/k8s-course/site
echo "<h1>Hello from a bind mount</h1>" > ~/k8s-course/site/index.html

docker run -d --name site -p 8082:80 \
  -v ~/k8s-course/site:/usr/share/nginx/html:ro nginx:1.27
curl http://localhost:8082

# Edit the file on the host and refresh: the change appears instantly
echo "<h1>Updated!</h1>" > ~/k8s-course/site/index.html
curl http://localhost:8082

docker rm -f site
```

---

### Lab 1.7.9 — Container networking

```bash
# Default bridge network
docker network ls

# Create a user-defined network (gives automatic DNS by container name)
docker network create appnet

docker run -d --name backend --network appnet hello-go:1.0
docker run --rm --network appnet curlimages/curl curl -s http://backend:8080
# ^ "backend" resolved by name through Docker's built-in DNS

# Inspect
docker network inspect appnet

# Cleanup
docker rm -f backend
docker network rm appnet
```

> **Preview:** Kubernetes provides this idea at cluster scale: every Pod gets an IP, and Services provide stable DNS names (Chapter 7).

---

### Lab 1.7.10 — Push an image to a registry

Using Docker Hub (free account required; replace `YOURUSER`):

```bash
docker login

# Tag your image with your registry namespace
docker tag myapp:1.0 YOURUSER/myapp:1.0

docker push YOURUSER/myapp:1.0

# Prove it works from anywhere
docker rmi YOURUSER/myapp:1.0 myapp:1.0
docker run --rm -d -p 8080:8080 YOURUSER/myapp:1.0
curl http://localhost:8080
```

Alternatives: GitHub Container Registry (`ghcr.io/USER/...`), or a **local registry** for offline practice:

```bash
docker run -d -p 5000:5000 --name registry registry:2
docker tag myapp:1.0 localhost:5000/myapp:1.0
docker push localhost:5000/myapp:1.0
curl http://localhost:5000/v2/_catalog
```

---

### Lab 1.7.11 — Docker Compose (multi-container on one host)

A taste of describing an application declaratively (a stepping stone to Kubernetes manifests).

**`compose.yaml`** (in `ch01-app`)

```yaml
services:
  web:
    build: .
    ports:
      - "8080:8080"
    environment:
      APP_VERSION: "compose-1.0"
    depends_on:
      - cache
  cache:
    image: redis:7-alpine
```

```bash
docker compose up -d --build
docker compose ps
curl http://localhost:8080
docker compose logs web
docker compose down
```

Notice the pattern: **you declare what you want in YAML; the tool makes it so.** Kubernetes takes this idea much further.

---

### Lab 1.7.12 — Cleanup

```bash
docker ps -a                       # what's left?
docker rm -f $(docker ps -aq)      # remove all containers (careful!)
docker system df                   # disk usage
docker system prune                # remove unused data (asks for confirmation)
```

---

## 1.8 Dockerfile and Image Best Practices

| Practice | Why |
|---|---|
| Use small, trusted base images (`-slim`, distroless) | Smaller size, fewer vulnerabilities |
| Pin versions (`python:3.12-slim`, `flask==3.0.3`) | Reproducible builds |
| Order instructions from least to most frequently changing | Better layer caching |
| Combine related `RUN` commands and clean caches in the same layer | Smaller layers |
| Use multi-stage builds | Exclude build tools from runtime image |
| Run as a **non-root** user | Limits damage if compromised |
| One main process per container | Simpler scaling, logging, and health handling |
| Use `.dockerignore` | Faster builds, no secrets accidentally copied |
| Never bake secrets into images | Image layers are readable by anyone with the image |
| Use exec form for `CMD`/`ENTRYPOINT` | Correct signal handling for graceful shutdown |
| Log to stdout/stderr | Kubernetes and Docker collect logs from there |
| Make containers stateless; keep state in volumes/databases | Enables moving and scaling freely |
| Scan images (e.g., Trivy, Grype) | Find known vulnerabilities |

### The 12-factor app in a nutshell

Kubernetes works best with apps that follow **12-factor** principles: config in environment variables, stateless processes, logs as event streams, fast startup and graceful shutdown, disposable processes, dev/prod parity. Aim for these when designing services.

---

## 1.9 Common Pitfalls and Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `permission denied ... docker.sock` | User not in `docker` group | `sudo usermod -aG docker $USER` and re-login |
| `port is already allocated` | Host port in use | Use a different host port or stop the other process |
| Container exits immediately | Main process finished or crashed | `docker logs <name>`; check `CMD`/`ENTRYPOINT` |
| App unreachable from host | Listening on `127.0.0.1` inside container | Bind to `0.0.0.0` |
| `exec format error` | Image architecture mismatch (e.g., ARM vs AMD64) | Use `--platform` or build multi-arch images |
| Exit code `137` | OOM-killed or `SIGKILL` | Increase memory limit; fix leak |
| Exit code `143` | Stopped with `SIGTERM` | Normal on `docker stop` |
| Build always re-installs dependencies | Files copied before dependency install | Reorder Dockerfile |
| Data disappears | Stored in container writable layer | Use volumes |
| `no space left on device` | Old images/volumes accumulating | `docker system prune` |
| `pull access denied` | Wrong name or private image | Check spelling; `docker login` |

**Debugging toolkit:**

```bash
docker logs <c>              # output
docker inspect <c>           # config and state
docker exec -it <c> sh       # shell inside
docker stats                 # live resource usage
docker events                # daemon events
docker diff <c>              # files changed in the container layer
```

---

## 1.10 Exercises

### Exercise 1 — Concept check (short answers)
1. Name three Linux kernel features that make containers possible and what each does.
2. Why can a container start much faster than a VM?
3. What is the difference between an image and a container?
4. Why is the `latest` tag discouraged in production?
5. In one sentence, what is the "desired state" model and why is it central to Kubernetes?

### Exercise 2 — Explore a container
Run `nginx:1.27` and answer using commands (not guesses):
1. What is the container's IP address?
2. Which user does the nginx master process run as?
3. How many layers does the image have?
4. Which port does the image declare via `EXPOSE`?

### Exercise 3 — Environment-driven configuration
Modify `app.py` from Lab 1.7.6 to return a `GREETING` value read from an environment variable (default: `"Hello"`). Rebuild as `myapp:1.2` and run two containers simultaneously on ports 8081 and 8082 with different greetings.

### Exercise 4 — Optimize an image
Below is a poor Dockerfile. List **at least five** problems and rewrite it.

```dockerfile
FROM ubuntu:latest
RUN apt-get update
RUN apt-get install -y python3 python3-pip
COPY . /app
WORKDIR /app
RUN pip3 install -r requirements.txt
ENV DB_PASSWORD=supersecret123
EXPOSE 8080
CMD python3 app.py
```

### Exercise 5 — Measure the benefit of multi-stage builds
Build the Go app from Lab 1.7.7 as a **single-stage** image (`FROM golang:1.22`, build and run in the same image) and compare its size with the multi-stage version. Record both sizes.

### Exercise 6 — Persistence
Run a `redis:7-alpine` container with a named volume mounted at `/data`. Store a key with `redis-cli`, force a save (`SAVE`), remove the container, start a new container with the same volume, and verify the key still exists.

### Exercise 7 — Networking
Create a user-defined network. Start a `redis:7-alpine` container named `cache` and a second `redis:7-alpine` container used as a client (`redis-cli -h cache ping`). Verify that `cache` is resolved by name. Then try the same on the *default* bridge network and explain what happens.

### Exercise 8 — Graceful shutdown
Write a small script (Python or Bash) that prints a message when it receives `SIGTERM` and then exits. Package it in a container using **exec form** `CMD`. Run `docker stop` and time how long it takes. Repeat using **shell form** and compare. Explain the difference.

### Exercise 9 — Mini design question (no commands)
You run an e-commerce site with a web front end, an API, a database, and a background worker that sends emails. List which Kubernetes-style problems (from Section 1.5) you would face at 10x traffic and how a container orchestrator could help with each.

### Exercise 10 — Challenge: Compose stack
Create a `compose.yaml` with a Flask app that increments a counter stored in Redis and returns it on each request (`/` → `{"visits": N}`). Use a named volume so the counter survives `docker compose down` (without `-v`) and `up`.

---

## 1.11 Exercise Solutions

<details>
<summary><strong>Solution 1 — Concept check</strong></summary>

1. **Namespaces** (isolate what a process sees: PIDs, network, mounts, hostname, users), **cgroups** (limit and account for CPU, memory, I/O), **union/overlay filesystems** (layered, shareable image filesystems).
2. A container is just a process on the host kernel; there is no guest OS to boot.
3. An image is a read-only template; a container is a running (or stopped) instance of it with a writable layer on top.
4. `latest` is a moving tag: the same name can point to different content over time, making rollbacks and reproducibility unreliable.
5. You declare what you want (e.g., 3 replicas of v2); controllers continuously compare actual state to desired state and correct differences, giving self-healing and automation.
</details>

<details>
<summary><strong>Solution 2 — Explore a container</strong></summary>

```bash
docker run -d --name n nginx:1.27
docker inspect n --format '{{.NetworkSettings.IPAddress}}'          # 1. IP
docker exec n ps -o user,pid,cmd -C nginx                            # 2. root (master) and nginx (workers)
docker image inspect nginx:1.27 --format '{{len .RootFS.Layers}}'    # 3. layer count
docker image inspect nginx:1.27 --format '{{.Config.ExposedPorts}}'  # 4. map[80/tcp:{}]
docker rm -f n
```
If `ps` is missing in the image, use `docker top n` instead.
</details>

<details>
<summary><strong>Solution 3 — Environment-driven config</strong></summary>

In `app.py`:
```python
GREETING = os.getenv("GREETING", "Hello")
# ...
return jsonify(message=f"{GREETING} from my first container!", hostname=socket.gethostname(), version=VERSION)
```
Then:
```bash
docker build -t myapp:1.2 .
docker run -d --name a -p 8081:8080 -e GREETING="Hi" myapp:1.2
docker run -d --name b -p 8082:8080 -e GREETING="Hola" myapp:1.2
curl localhost:8081; curl localhost:8082
docker rm -f a b
```
</details>

<details>
<summary><strong>Solution 4 — Optimize an image</strong></summary>

**Problems:**
1. `ubuntu:latest` — unpinned and large base image
2. `apt-get update` in a separate `RUN` — stale cache issues and extra layer
3. No cleanup of apt lists — bigger image
4. `COPY . /app` before installing dependencies — breaks layer caching
5. Secret (`DB_PASSWORD`) baked into the image
6. Runs as root
7. Shell-form `CMD` — poor signal handling
8. No `.dockerignore` (may copy `.git`, secrets, etc.)

**Rewrite:**
```dockerfile
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN useradd --create-home appuser
USER appuser
EXPOSE 8080
CMD ["python", "app.py"]
```
Pass the password at runtime: `docker run -e DB_PASSWORD=...` (and later, use Kubernetes Secrets).
</details>

<details>
<summary><strong>Solution 5 — Multi-stage benefit</strong></summary>

Single-stage Dockerfile:
```dockerfile
FROM golang:1.22
WORKDIR /src
COPY go.mod main.go ./
RUN CGO_ENABLED=0 go build -o /hello .
ENTRYPOINT ["/hello"]
```
```bash
docker build -t hello-go:single .
docker images | grep hello-go
```
Expect roughly several hundred MB (the Go toolchain image) versus a few MB for the distroless multi-stage image.
</details>

<details>
<summary><strong>Solution 6 — Persistence</strong></summary>

```bash
docker run -d --name r1 -v redisdata:/data redis:7-alpine
docker exec r1 redis-cli set course kubernetes
docker exec r1 redis-cli save
docker rm -f r1
docker run -d --name r2 -v redisdata:/data redis:7-alpine
docker exec r2 redis-cli get course        # "kubernetes"
docker rm -f r2 && docker volume rm redisdata
```
</details>

<details>
<summary><strong>Solution 7 — Networking</strong></summary>

```bash
docker network create net1
docker run -d --name cache --network net1 redis:7-alpine
docker run --rm --network net1 redis:7-alpine redis-cli -h cache ping     # PONG

# Default bridge:
docker run -d --name cache2 redis:7-alpine
docker run --rm redis:7-alpine redis-cli -h cache2 ping     # fails: name not resolved
```
The default bridge network has no automatic DNS by container name; user-defined networks do.
Cleanup: `docker rm -f cache cache2; docker network rm net1`.
</details>

<details>
<summary><strong>Solution 8 — Graceful shutdown</strong></summary>

`handler.py`:
```python
import signal, sys, time

def on_term(signum, frame):
    print("Got SIGTERM, shutting down cleanly", flush=True)
    sys.exit(0)

signal.signal(signal.SIGTERM, on_term)
print("running", flush=True)
while True:
    time.sleep(1)
```
`Dockerfile`:
```dockerfile
FROM python:3.12-slim
COPY handler.py .
CMD ["python", "handler.py"]           # exec form
```
```bash
docker build -t sig:exec .
docker run -d --name s sig:exec
time docker stop s          # ~instant, message printed (check docker logs s)
```
For shell form (`CMD python handler.py`), the shell may be PID 1 and might not forward SIGTERM in some setups, so `docker stop` waits the default 10 seconds and then sends SIGKILL. (Behavior can vary depending on the shell and base image, but exec form is always the safe choice.)
</details>

<details>
<summary><strong>Solution 9 — Design question (sample answer)</strong></summary>

- **Scaling:** web/API replicas need to grow with traffic → autoscaling.
- **Failures:** crashes or node loss → self-healing and rescheduling.
- **Releases:** deploying new API versions without downtime → rolling updates, rollbacks.
- **Discovery:** the web tier finding the API and the API finding the DB → Services and DNS.
- **Config/secrets:** DB credentials, email provider keys → ConfigMaps and Secrets.
- **State:** the database needs persistent storage → PersistentVolumes/StatefulSets.
- **Background work:** worker scales independently of web → separate Deployment with its own autoscaling.
- **Resource fairness:** batch email jobs shouldn't starve the API → requests/limits and scheduling.
</details>

<details>
<summary><strong>Solution 10 — Compose stack</strong></summary>

`app.py`:
```python
import os
import redis
from flask import Flask, jsonify

app = Flask(__name__)
r = redis.Redis(host=os.getenv("REDIS_HOST", "cache"), port=6379)

@app.route("/")
def index():
    return jsonify(visits=r.incr("visits"))

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080)
```
`requirements.txt`:
```
flask==3.0.3
redis==5.0.8
```
`compose.yaml`:
```yaml
services:
  web:
    build: .
    ports: ["8080:8080"]
    depends_on: [cache]
  cache:
    image: redis:7-alpine
    command: ["redis-server", "--appendonly", "yes"]
    volumes:
      - redisdata:/data
volumes:
  redisdata:
```
```bash
docker compose up -d --build
curl localhost:8080; curl localhost:8080
docker compose down            # keeps the volume
docker compose up -d
curl localhost:8080            # continues counting ✔
docker compose down -v         # removes the volume
```
</details>

---

## 1.12 Quick Reference Cheat Sheet

```bash
# ---------- Images ----------
docker pull <image>:<tag>
docker images                          # list
docker build -t name:tag .             # build
docker tag src:tag dst:tag             # add another name
docker push <registry/user/name:tag>
docker rmi <image>                     # remove
docker history <image>                 # layers
docker image prune                     # remove dangling images

# ---------- Containers ----------
docker run -d --name c -p 8080:80 img  # run in background
docker run --rm -it img sh             # throwaway interactive
docker ps / docker ps -a               # running / all
docker logs -f c                       # follow logs
docker exec -it c sh                   # shell inside
docker stop c / docker start c / docker restart c
docker rm -f c                         # force remove
docker inspect c                       # details (JSON)
docker stats                           # live resource usage
docker cp c:/path ./local              # copy files out

# ---------- Volumes & Networks ----------
docker volume create/ls/inspect/rm
docker network create/ls/inspect/rm

# ---------- Compose ----------
docker compose up -d --build
docker compose ps / logs -f / down [-v]

# ---------- Cleanup ----------
docker system df
docker system prune [-a] [--volumes]
```

**Dockerfile skeleton**

```dockerfile
FROM <base>:<pinned-tag>
WORKDIR /app
COPY <deps-file> .
RUN <install deps>
COPY . .
USER <non-root>
EXPOSE <port>
CMD ["executable", "arg"]
```

---

## 1.13 Chapter Summary

- Containers package an app plus dependencies and share the host kernel, making them lightweight and portable compared to VMs.
- Under the hood: **namespaces** (isolation), **cgroups** (limits), and **layered filesystems** (images).
- Docker basics: images, containers, registries, Dockerfiles, volumes, networks, and Compose.
- Good images are small, pinned, cached well, non-root, and free of secrets.
- Running many containers across many machines in production needs **orchestration**: scheduling, self-healing, scaling, rollouts, discovery, config, storage, and security.
- **Kubernetes** solves this with a **declarative, desired-state model** driven by controllers that constantly reconcile reality with your intent.
- The Kubernetes ecosystem (CNCF) is broad; you'll learn it piece by piece.

---

## 1.14 Self-Assessment Quiz

**1.** Which Linux feature limits how much memory a container may use?
A) Namespaces  B) cgroups  C) SELinux  D) OverlayFS

**2.** A container's exit code is `137`. What most likely happened?
A) Clean exit  B) Segmentation fault only  C) Killed by SIGKILL (often OOM)  D) Permission error

**3.** Which Dockerfile ordering gives the best caching?
A) `COPY . .` then `RUN pip install`  B) `COPY requirements.txt` → `RUN pip install` → `COPY . .`

**4.** True or false: `EXPOSE 8080` publishes port 8080 on the host.

**5.** What does the Kubernetes control loop do?
A) Builds images  B) Compares desired and actual state and acts to reconcile  C) Encrypts traffic  D) Stores images

**6.** Which is *not* a benefit of a multi-stage build?
A) Smaller runtime image  B) Fewer build tools in production  C) Faster hardware  D) Reduced attack surface

**7.** Why should containers log to stdout/stderr?

**8.** Name two problems Kubernetes solves that plain `docker run` does not.

<details>
<summary><strong>Answers</strong></summary>

1. **B** — cgroups.
2. **C** — SIGKILL (128 + 9), commonly an out-of-memory kill.
3. **B**.
4. **False** — `EXPOSE` only documents the port; use `-p` (or Kubernetes Services) to make it reachable.
5. **B**.
6. **C**.
7. Container platforms collect logs from those streams, so logs can be aggregated without files inside containers.
8. Any two of: self-healing, rescheduling after node failure, autoscaling, rolling updates/rollbacks, service discovery/load balancing, cluster-wide config/secrets, storage orchestration.
</details>

---

## 1.15 Further Reading

- Kubernetes documentation — *Overview*: <https://kubernetes.io/docs/concepts/overview/>
- Docker documentation — *Dockerfile best practices*: <https://docs.docker.com/build/building/best-practices/>
- Open Container Initiative: <https://opencontainers.org/>
- CNCF Cloud Native Landscape: <https://landscape.cncf.io/>
- The Twelve-Factor App: <https://12factor.net/>
- Paper: *Large-scale cluster management at Google with Borg*

---

## Cleanup Checklist (before Chapter 2)

- [ ] `docker ps -a` shows no leftover containers you care about
- [ ] Project files saved in `~/k8s-course/`
- [ ] `docker version` works (you'll use Docker again to run local clusters with kind)

**Next up → Chapter 2: Kubernetes Architecture**
