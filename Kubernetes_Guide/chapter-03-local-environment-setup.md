# Chapter 3: Setting Up a Local Environment

> **Part 1 — Foundations** | Estimated time: 3–4 hours | Level: Beginner

## What you will learn

By the end of this chapter you will be able to:

- Install and configure `kubectl` on Linux, macOS, or Windows
- Choose between minikube, kind, k3d, and Docker Desktop Kubernetes, and know their trade-offs
- Create, stop, and delete local clusters (single-node and multi-node)
- Understand `kubeconfig` files, clusters, users, and contexts, and switch safely between clusters
- Run health checks to confirm a cluster is working
- Deploy a first application and reach it from your browser
- Load your own locally built images into a local cluster
- Set up productivity tools: shell completion, aliases, `kubectx`/`kubens`, `k9s`, and `stern`

## Prerequisites

- Chapters 1 and 2 completed
- Docker installed and running
- A machine with **at least 2 CPU cores and 4 GB RAM free** (8 GB+ recommended for multi-node clusters)
- Terminal access (WSL2 on Windows is strongly recommended)

---

## 3.1 The Local Kubernetes Landscape

You don't need a cloud account to learn Kubernetes. Several tools run a real, conformant cluster on your laptop.

### 3.1.1 Comparison

| Tool | How it works | Multi-node | Startup | Best for |
|---|---|---|---|---|
| **kind** | Each node is a Docker container running kubeadm-based Kubernetes | Yes | Fast (~30–60s) | Learning architecture, CI pipelines, testing multi-node behavior |
| **minikube** | Runs a VM or a container (driver-based) with many built-in add-ons | Yes | Medium | Beginners; easy add-ons (`ingress`, `metrics-server`, dashboard) |
| **k3d** | Runs **k3s** (lightweight Kubernetes) inside Docker containers | Yes | Very fast | Low-resource machines, quick throwaway clusters |
| **Docker Desktop** | Built-in single-node cluster (newer versions also offer a kind-based option) | Limited | Medium | Simple "just works" on macOS/Windows |
| **k3s / MicroK8s** | Lightweight distributions installed directly on Linux hosts | Yes | Fast | Edge, Raspberry Pi, small servers, home labs |
| **kubeadm** | Official bootstrapping tool for real clusters (Chapter 28) | Yes | Slow | Learning production-style installs on VMs |

### 3.1.2 Which should you choose?

- **Default recommendation for this course: `kind`** (used in Chapter 2) for its fidelity to real clusters and multi-node support.
- Choose **minikube** if you like built-in add-ons and a dashboard.
- Choose **k3d** if RAM is tight or you want the fastest cluster creation.
- All of them run *conformant* Kubernetes, so the YAML and `kubectl` commands you learn work everywhere.

> **Important:** Local clusters differ from cloud clusters in networking (no real cloud load balancers), storage (local disks), and scale. We'll note the differences when they matter.

---

## 3.2 Installing kubectl

`kubectl` is the command-line client for the Kubernetes API (Chapter 2: it's just an HTTP client with great ergonomics).

### 3.2.1 Linux

```bash
# Download the latest stable release (amd64). For ARM64 replace "amd64" with "arm64".
curl -LO "https://dl.k8s.io/release/$(curl -L -s https://dl.k8s.io/release/stable.txt)/bin/linux/amd64/kubectl"

# (Optional but recommended) verify the checksum
curl -LO "https://dl.k8s.io/release/$(curl -L -s https://dl.k8s.io/release/stable.txt)/bin/linux/amd64/kubectl.sha256"
echo "$(cat kubectl.sha256)  kubectl" | sha256sum --check

# Install
sudo install -o root -g root -m 0755 kubectl /usr/local/bin/kubectl

kubectl version --client
```

Alternatives: your distro's package manager, the Kubernetes apt/yum repositories (see the official docs), or `snap install kubectl --classic`.

### 3.2.2 macOS

```bash
brew install kubectl
kubectl version --client
```

### 3.2.3 Windows

```powershell
winget install -e --id Kubernetes.kubectl
# or: choco install kubernetes-cli
kubectl version --client
```

> **Windows tip:** Install **WSL2** with Ubuntu and follow the Linux instructions inside it. Enable Docker Desktop's WSL integration so `docker` works there too. Most tutorials assume a Linux-style shell.

### 3.2.4 Version skew rule

`kubectl` is supported within **±1 minor version** of the API server. For example, kubectl 1.30 works with API servers 1.29, 1.30, and 1.31. When you use clusters of different versions, expect warnings if you stray further.

```bash
kubectl version           # shows client version and (if connected) server version
```

### 3.2.5 Shell completion and the `k` alias (highly recommended)

**Bash**

```bash
sudo apt-get install -y bash-completion        # if not already installed (Debian/Ubuntu)
echo 'source <(kubectl completion bash)' >> ~/.bashrc
echo 'alias k=kubectl' >> ~/.bashrc
echo 'complete -o default -F __start_kubectl k' >> ~/.bashrc
source ~/.bashrc
```

**Zsh**

```bash
echo 'source <(kubectl completion zsh)' >> ~/.zshrc
echo 'alias k=kubectl' >> ~/.zshrc
echo 'compdef k=kubectl' >> ~/.zshrc      # completion for the alias
source ~/.zshrc
```

**PowerShell**

```powershell
kubectl completion powershell | Out-String | Invoke-Expression
Set-Alias -Name k -Value kubectl
```

Test it: type `kubectl get po` then press **Tab**. From now on, this course sometimes writes `k` for `kubectl`; both are equivalent.

### 3.2.6 Other useful tools (install as you go)

| Tool | Purpose | Install (macOS example) |
|---|---|---|
| **kubectx / kubens** | Fast context and namespace switching | `brew install kubectx` |
| **k9s** | Terminal UI for exploring clusters | `brew install k9s` |
| **stern** | Tail logs from multiple Pods at once | `brew install stern` |
| **jq / yq** | Process JSON / YAML output | `brew install jq yq` |
| **krew** | Plugin manager for kubectl | See <https://krew.sigs.k8s.io/> |
| **Lens / Headlamp** | Desktop GUIs | Download from vendors |
| **helm** | Package manager (Chapter 22) | `brew install helm` |

---

## 3.3 Option A: kind (Kubernetes IN Docker)

### 3.3.1 Install

```bash
# macOS
brew install kind

# Linux (amd64; check https://kind.sigs.k8s.io/docs/user/quick-start/ for latest)
curl -Lo ./kind https://kind.sigs.k8s.io/dl/latest/kind-linux-amd64
chmod +x ./kind
sudo mv ./kind /usr/local/bin/kind

# Windows
winget install Kubernetes.kind      # or: choco install kind

kind version
```

### 3.3.2 Create clusters

```bash
# Simplest: one control plane node named "kind"
kind create cluster

# Named cluster
kind create cluster --name dev

# Pin a specific Kubernetes version (choose an image tag from the kind release notes)
# kind create cluster --name dev --image kindest/node:v1.30.0

# List and inspect
kind get clusters
kind get nodes --name dev
kubectl cluster-info --context kind-dev
```

### 3.3.3 A reusable, declarative cluster config

Infrastructure as code applies even locally. Save this as `kind-dev.yaml`:

```yaml
kind: Cluster
apiVersion: kind.x-k8s.io/v1alpha4
name: dev
nodes:
  - role: control-plane
    kubeadmConfigPatches:
      - |
        kind: InitConfiguration
        nodeRegistration:
          kubeletExtraArgs:
            node-labels: "ingress-ready=true"
    extraPortMappings:          # expose ports of the node container on your laptop
      - containerPort: 80
        hostPort: 80
        protocol: TCP
      - containerPort: 443
        hostPort: 443
        protocol: TCP
  - role: worker
  - role: worker
```

```bash
kind delete cluster --name dev          # if one already exists
kind create cluster --config kind-dev.yaml
kubectl get nodes
```

The `extraPortMappings` and `ingress-ready` label will be used in Chapter 8 (Ingress). You can also change Kubernetes versions per node, mount host folders into nodes, and adjust networking through this file.

### 3.3.4 kind day-to-day

```bash
kind get clusters
kind export kubeconfig --name dev       # re-create the kubeconfig entry if lost
kind load docker-image myapp:1.0 --name dev    # copy a local image into all nodes
kind delete cluster --name dev
```

**Notes and limits**

- kind clusters **do not survive a Docker restart cleanly** in all cases. If a cluster misbehaves after a reboot, deleting and recreating it takes about a minute.
- There is no built-in LoadBalancer implementation (Services of type `LoadBalancer` stay `<pending>`; workarounds are covered in Chapter 7).
- The default StorageClass uses node-local storage (fine for learning).
- `docker exec -it <cluster>-control-plane bash` gets you into a node.

---

## 3.4 Option B: minikube

### 3.4.1 Install

```bash
# macOS
brew install minikube

# Linux (amd64)
curl -LO https://storage.googleapis.com/minikube/releases/latest/minikube-linux-amd64
sudo install minikube-linux-amd64 /usr/local/bin/minikube

# Windows
winget install Kubernetes.minikube      # or: choco install minikube

minikube version
```

### 3.4.2 Drivers

minikube can run Kubernetes in different environments ("drivers"):

| Driver | Notes |
|---|---|
| `docker` | Runs the node as a container; simplest and works on all OSes |
| `hyperkit` / `qemu` / `vfkit` | macOS virtualization options |
| `hyperv` | Windows |
| `kvm2` / `virtualbox` | Linux / cross-platform VMs |
| `none` | Runs directly on the host (Linux only; not for laptops) |

### 3.4.3 Create and manage clusters

```bash
# A single-node cluster using Docker
minikube start --driver=docker

# A named profile with 2 nodes and explicit resources
minikube start -p demo --driver=docker --nodes=2 --cpus=2 --memory=4096

minikube status -p demo
minikube profile list
kubectl get nodes

minikube stop -p demo          # stop but keep the cluster state
minikube start -p demo         # resume
minikube delete -p demo        # remove
```

### 3.4.4 Add-ons (a minikube strength)

```bash
minikube addons list
minikube addons enable metrics-server     # enables `kubectl top`
minikube addons enable ingress            # NGINX ingress controller
minikube addons enable dashboard
minikube dashboard                        # opens the web UI (Ctrl+C to stop)
```

### 3.4.5 Reaching Services from your machine

```bash
kubectl create deployment hello --image=nginx:1.27
kubectl expose deployment hello --type=NodePort --port=80

minikube service hello --url              # prints a URL you can open
minikube tunnel                           # (separate terminal) gives LoadBalancer Services an IP
```

### 3.4.6 Loading local images and debugging

```bash
minikube image load myapp:1.0             # copy image into the cluster
minikube ssh                              # shell into the node
minikube logs
```

---

## 3.5 Option C: k3d (k3s in Docker)

**k3s** is a lightweight, certified Kubernetes distribution (single binary, low memory). **k3d** runs it inside Docker containers for quick local clusters. It comes with **Traefik** ingress and a **local-path** storage provisioner by default.

### 3.5.1 Install

```bash
# macOS
brew install k3d

# Linux/macOS (install script)
curl -s https://raw.githubusercontent.com/k3d-io/k3d/main/install.sh | bash

# Windows
choco install k3d

k3d version
```

### 3.5.2 Create and manage clusters

```bash
# 1 server + 2 agents (workers); map host port 8080 to the built-in load balancer's port 80
k3d cluster create dev --servers 1 --agents 2 -p "8080:80@loadbalancer"

k3d cluster list
kubectl get nodes
kubectl config current-context           # k3d-dev

k3d cluster stop dev
k3d cluster start dev
k3d cluster delete dev

# Load a local image
k3d image import myapp:1.0 -c dev
```

k3d clusters are the quickest to create (often 15–30 seconds) and the lightest on RAM.

---

## 3.6 Option D: Docker Desktop Kubernetes

1. Open **Docker Desktop → Settings → Kubernetes**
2. Enable Kubernetes and apply (the first start downloads images and may take a few minutes)
3. The context appears as `docker-desktop`

```bash
kubectl config use-context docker-desktop
kubectl get nodes
```

Simplest setup on macOS/Windows, but you have less control over versions and topology. Use kind or minikube when you need multi-node behavior.

---

## 3.7 Understanding kubeconfig

`kubectl` needs to know **which cluster** to talk to and **who you are**. This lives in a **kubeconfig** file.

### 3.7.1 Where it lives

- Default: `~/.kube/config`
- Override with the `KUBECONFIG` environment variable (a colon-separated list of files on Linux/macOS, semicolon on Windows)
- Override per command with `--kubeconfig <file>`

### 3.7.2 Structure

```yaml
apiVersion: v1
kind: Config
current-context: kind-dev            # ← the active context

clusters:                            # WHERE: API server addresses + CA certs
  - name: kind-dev
    cluster:
      server: https://127.0.0.1:41235
      certificate-authority-data: <base64 CA cert>

users:                               # WHO: credentials
  - name: kind-dev
    user:
      client-certificate-data: <base64>
      client-key-data: <base64>

contexts:                            # WHICH combination (+ default namespace)
  - name: kind-dev
    context:
      cluster: kind-dev
      user: kind-dev
      namespace: default
```

```
 context = cluster + user + (default) namespace
```

> **Security:** A kubeconfig contains credentials. Anyone who has your kubeconfig can act as you. Never commit it to Git or paste it into chats or tickets.

### 3.7.3 Context names by tool

| Tool | Context name |
|---|---|
| kind | `kind-<cluster-name>` |
| minikube | `<profile-name>` (default `minikube`) |
| k3d | `k3d-<cluster-name>` |
| Docker Desktop | `docker-desktop` |
| Cloud (examples) | Long ARNs / `gke_project_region_name` / AKS names |

### 3.7.4 Essential commands

```bash
kubectl config get-contexts                  # list all contexts (* = current)
kubectl config current-context
kubectl config use-context kind-dev          # switch cluster
kubectl config view                          # show merged config (secrets redacted)
kubectl config view --minify                 # only the current context
kubectl config view --minify --raw           # includes secrets (careful!)

# Set a default namespace for the current context
kubectl config set-context --current --namespace=kube-system
kubectl config view --minify | grep namespace

# One-off overrides without switching
kubectl --context kind-dev get nodes
kubectl -n kube-system get pods
kubectl get pods -A                          # all namespaces
```

### 3.7.5 Merging kubeconfigs

```bash
cp ~/.kube/config ~/.kube/config.bak                     # always back up first
KUBECONFIG=~/.kube/config:~/Downloads/other-cluster.yaml \
  kubectl config view --flatten > /tmp/merged-config
mv /tmp/merged-config ~/.kube/config
chmod 600 ~/.kube/config
```

### 3.7.6 Faster switching: kubectx and kubens

```bash
kubectx                  # list contexts
kubectx kind-dev         # switch context
kubectx -                # switch back to the previous one
kubens                   # list namespaces
kubens kube-system       # switch default namespace
```

### 3.7.7 Avoiding disasters with multiple clusters

- **Always know your current context** before running anything destructive. Add it to your shell prompt (e.g., `kube-ps1`, Starship's Kubernetes module, or Oh My Zsh's `kube-ps1` plugin).
- Use different terminal colors/profiles for production contexts.
- Prefer `--context` explicitly in scripts.
- Name contexts clearly (`kubectl config rename-context old new`).

---

## 3.8 Verifying a Healthy Cluster

Use this checklist any time you create or inherit a cluster.

```bash
# 1. Can we reach the API server, and what versions are we running?
kubectl version
kubectl cluster-info

# 2. Are all nodes Ready?
kubectl get nodes -o wide

# 3. Are system Pods healthy?
kubectl get pods -A
kubectl get pods -A --field-selector=status.phase!=Running,status.phase!=Succeeded

# 4. Does the API report itself ready?
kubectl get --raw='/readyz?verbose' | tail -5

# 5. Any warnings?
kubectl get events -A --sort-by=.lastTimestamp | tail -15

# 6. Resource usage (needs metrics-server: bundled with k3d/k3s, not installed by default in kind)
kubectl top nodes
```

**What "healthy" looks like**

| Check | Expected |
|---|---|
| Nodes | All `Ready` |
| `kube-system` Pods | `Running` (or `Completed` for jobs) |
| CoreDNS | 2 replicas `Running` |
| `readyz` | `readyz check passed` |
| Events | No repeated `Failed*` / `BackOff` warnings |

### The smoke test

A quick end-to-end test proves scheduling, image pulling, Pod networking, Services, and DNS all work:

```bash
kubectl create deployment smoke --image=nginx:1.27
kubectl rollout status deployment/smoke           # waits until available
kubectl expose deployment smoke --port=80

# Test Service + DNS from inside the cluster
kubectl run curl --rm -it --restart=Never --image=curlimages/curl -- \
  curl -s -o /dev/null -w "HTTP %{http_code}\n" http://smoke

# Cleanup
kubectl delete service,deployment smoke
```

Expected output: `HTTP 200`. If this works, your cluster can schedule, pull, network, and resolve names.

---

## 3.9 Hands-On Lab: Set Up and Use Your Local Environment

### Lab 3.9.1 — Prepare your shell

```bash
mkdir -p ~/k8s-course/ch03 && cd ~/k8s-course/ch03

kubectl version --client
docker version --format '{{.Server.Version}}'

# Completion + alias (from Section 3.2.5), then confirm:
k version --client
```

### Lab 3.9.2 — Create your main learning cluster (kind)

Save the config from Section 3.3.3 as `kind-dev.yaml`, then:

```bash
kind create cluster --config kind-dev.yaml
kubectl config current-context           # kind-dev
kubectl get nodes -o wide
docker ps --format 'table {{.Names}}\t{{.Status}}'
```

Run the full health checklist from Section 3.8, including the smoke test. Record the Kubernetes version and node names.

### Lab 3.9.3 — Explore kubeconfig

```bash
cat ~/.kube/config | head -30                      # note certificate data is base64
kubectl config get-contexts
kubectl config view --minify
kubectl config view --minify -o jsonpath='{.clusters[0].cluster.server}'; echo

# Change the default namespace, then change it back
kubectl config set-context --current --namespace=kube-system
kubectl get pods                                   # shows kube-system without -n
kubectl config set-context --current --namespace=default
```

### Lab 3.9.4 — Create a second cluster and switch contexts

Pick minikube **or** k3d (whichever you want to try):

```bash
# Option 1: k3d
k3d cluster create second --servers 1 --agents 1 -p "8081:80@loadbalancer"

# Option 2: minikube
minikube start -p second --driver=docker

# Then:
kubectl config get-contexts
kubectl config use-context kind-dev
kubectl get nodes
kubectl config use-context k3d-second      # or "second" for minikube
kubectl get nodes

# One-off targeting without switching
kubectl --context kind-dev get nodes
```

Compare: number of nodes, Kubernetes versions, and the Pods in `kube-system` in each cluster (`kubectl get pods -A --context <name>`). Note the differences (k3d includes Traefik and local-path-provisioner; kind includes kindnet; minikube includes storage-provisioner).

### Lab 3.9.5 — Deploy and reach an application

```bash
kubectl config use-context kind-dev

kubectl create deployment web --image=nginx:1.27 --replicas=2
kubectl rollout status deployment/web
kubectl get pods -o wide

# Reach it from your laptop using port-forward
kubectl port-forward deployment/web 8080:80
# In another terminal:
curl -I http://localhost:8080
# Ctrl+C the port-forward when done
```

`kubectl port-forward` tunnels a local port to a Pod through the API server: it works on any cluster and needs no Service or Ingress. It's the simplest debugging tool you have.

```bash
# Look at logs and open a shell in a Pod
kubectl logs deployment/web
kubectl exec -it deployment/web -- sh -c 'nginx -v; ls /usr/share/nginx/html'
```

### Lab 3.9.6 — Run your own image in the cluster

This uses the Flask app from Chapter 1 (`~/k8s-course/ch01-app`). If you skipped it, use any image you built locally.

```bash
cd ~/k8s-course/ch01-app
docker build -t myapp:1.0 .

# Try WITHOUT loading the image. It fails because the cluster nodes can't see your local Docker images
kubectl create deployment myapp --image=myapp:1.0
kubectl get pods -l app=myapp
kubectl describe pod -l app=myapp | tail -8      # ErrImagePull / ImagePullBackOff
```

Now load it into the cluster and restart:

```bash
kind load docker-image myapp:1.0 --name dev      # k3d: k3d image import myapp:1.0 -c second
                                                 # minikube: minikube image load myapp:1.0
kubectl rollout restart deployment/myapp
kubectl rollout status deployment/myapp
kubectl port-forward deployment/myapp 8082:8080 &
curl http://localhost:8082
kill %1
```

**Why it failed first:** Each kind node has its own container runtime with its own image store, separate from your host's Docker. Kubernetes tried to pull `myapp:1.0` from Docker Hub, where it doesn't exist.

**Two things to remember:**

1. Use a **specific tag** (like `1.0`). For the `:latest` tag Kubernetes defaults to `imagePullPolicy: Always`, which would try to pull from a registry and fail for a locally loaded image.
2. Reloading an image with the **same tag** doesn't restart existing Pods. Roll out again, or use a new tag each time (`myapp:1.1`).

> Optional: kind's docs describe a **local registry** setup (`localhost:5001`) that avoids `kind load` and mirrors a real workflow: <https://kind.sigs.k8s.io/docs/user/local-registry/>.

### Lab 3.9.7 — Generate YAML instead of writing it from scratch

```bash
# --dry-run=client does not create anything; -o yaml prints the manifest
kubectl create deployment demo --image=nginx:1.27 --replicas=2 --dry-run=client -o yaml > demo.yaml
cat demo.yaml

kubectl apply -f demo.yaml
kubectl get deployment demo

# Edit demo.yaml (change replicas to 4), then see what would change
kubectl diff -f demo.yaml
kubectl apply -f demo.yaml

kubectl delete -f demo.yaml
```

This "generate a skeleton, then edit" workflow is a huge time-saver and is standard practice (and essential for the CKA/CKAD exams).

### Lab 3.9.8 — Productivity tools

```bash
# k9s: terminal UI (press ? for help, : to switch resource type, / to filter, q to quit)
k9s

# Fast switching (if installed)
kubectx
kubens kube-system && kubens default

# stern: tail logs of many Pods
kubectl create deployment logger --image=busybox:1.36 --replicas=3 -- sh -c 'while true; do echo "hello from $HOSTNAME"; sleep 2; done'
stern logger
# Ctrl+C
kubectl delete deployment logger
```

### Lab 3.9.9 — Failure and recovery drills

Local clusters are disposable. Practice treating them that way:

```bash
# 1. Stop and restart Docker-based nodes
docker stop dev-worker
kubectl get nodes                       # shows NotReady after ~40s
docker start dev-worker
kubectl get nodes

# 2. Delete and rebuild the whole cluster from config in ~1 minute
kind delete cluster --name dev
kind create cluster --config kind-dev.yaml
kubectl get nodes
```

The second drill is the real lesson: **your cluster should be reproducible from a file.** Never hesitate to delete and recreate local clusters.

### Lab 3.9.10 — Clean up

```bash
kubectl config use-context kind-dev
kubectl delete deployment web myapp --ignore-not-found

# Remove the second cluster (whichever you created)
k3d cluster delete second
# or: minikube delete -p second

# Check Docker resource usage
docker stats --no-stream
```

Keep the `kind-dev` cluster for the coming chapters.

---

## 3.10 Resource Tips and Best Practices

| Tip | Why |
|---|---|
| Run **one cluster at a time** if RAM is limited | Each node costs memory; multi-node kind clusters use ~1 GB+ per node |
| Give Docker Desktop enough resources (CPU 4, RAM 6–8 GB if possible) | Avoids random Pod evictions and slow starts |
| Keep cluster configs in Git (`kind-dev.yaml`) | Reproducibility |
| Pin the Kubernetes version when matching production | Test the same API behavior |
| Use explicit image tags | Avoid `latest` pull-policy surprises |
| Put the current context in your shell prompt | Prevent running commands on the wrong cluster |
| Prefer `kubectl apply -f` over ad-hoc edits | Declarative, repeatable |
| Delete clusters you're not using | Free CPU/RAM/disk (`docker system df`) |
| Back up `~/.kube/config` before merging | Easy recovery |

---

## 3.11 Common Pitfalls and Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `The connection to the server localhost:8080 was refused` | No kubeconfig or none active | Check `KUBECONFIG`, `kubectl config get-contexts`, recreate/export the kubeconfig |
| `Unable to connect to the server: dial tcp 127.0.0.1:xxxxx: connect: connection refused` | Cluster stopped, Docker not running | Start Docker; `docker ps`; restart or recreate the cluster |
| `kind create cluster` hangs or fails on "Starting control-plane" | Not enough resources, old kernel, firewall/VPN issues | Increase Docker resources; `kind delete cluster`; check `docker info`; retry |
| `ErrImagePull` / `ImagePullBackOff` for a local image | Nodes can't see host images | `kind load docker-image` / `minikube image load` / `k3d image import`, and use a non-`latest` tag |
| `error: You must be logged in to the server (Unauthorized)` | Expired or wrong credentials | Refresh kubeconfig (cloud CLI login; `kind export kubeconfig`) |
| Commands hit the wrong cluster | Wrong current context | `kubectl config current-context`; switch with `use-context` |
| `Port already in use` for `port-forward` or kind `hostPort` | Another process is using that port | Choose another port or stop the other process |
| Node stays `NotReady` after start | CNI not ready, or resource pressure | `kubectl describe node`, `kubectl get pods -n kube-system`, check Docker resources |
| Cluster broke after reboot | Docker/containers restarted in an odd order | `docker start` the node containers, or recreate the cluster |
| `kubectl top` says "Metrics API not available" | metrics-server missing | Install metrics-server (minikube: `minikube addons enable metrics-server`; kind: see Chapter 15) |
| `Service type LoadBalancer` stuck `<pending>` | No cloud load balancer locally | Use `port-forward`, NodePort, `minikube tunnel`, or MetalLB (Chapter 7) |
| kubectl warning about version skew | Client and server differ by more than 1 minor | Install a matching kubectl |

**First-aid commands**

```bash
kubectl config current-context && kubectl get nodes
docker ps -a
kind get clusters
kubectl get pods -A
kubectl describe node <node> | tail -20
kubectl get events -A --sort-by=.lastTimestamp | tail -20
```

---

## 3.12 Exercises

### Exercise 1 — Concept check
1. What is the difference between a *cluster*, a *user*, and a *context* in kubeconfig?
2. Why does a kind cluster need `kind load docker-image`, whereas Docker Desktop's Kubernetes (which shares the host's Docker) often doesn't?
3. What is the version skew policy for `kubectl`?
4. What are two ways to point `kubectl` at a different kubeconfig file?
5. Name two things that differ between local clusters and cloud-managed clusters.

### Exercise 2 — Compare the tools
Create a cluster with each of kind and k3d (or minikube). Fill in a table with: creation time (use `time`), number of `kube-system` Pods, CNI used, default StorageClass name, Kubernetes version, and memory used by the cluster containers (`docker stats --no-stream`).

### Exercise 3 — Config-as-code
Write a kind config for a cluster named `lab` with **1 control plane and 3 workers**, where worker 3 is labeled `disk=ssd` (hint: `kubeadmConfigPatches` with `JoinConfiguration` and `kubeletExtraArgs.node-labels`). Create it, and verify the label with `kubectl get nodes --show-labels`.

### Exercise 4 — Namespace ergonomics
Without using `-n` in any command, list the Pods in `kube-system`, then create a Deployment in a new namespace `sandbox`, then return the context to the `default` namespace. Verify each step with `kubectl config view --minify`.

### Exercise 5 — Merge kubeconfigs safely
Create a second kind cluster named `other`. Then export its kubeconfig to a *separate* file (`kind get kubeconfig --name other > other.yaml`), remove its entry from `~/.kube/config` (`kubectl config delete-context`, `delete-cluster`, `unset users.<name>` as needed), and then use `KUBECONFIG` to work with both clusters again by merging them without losing the original file. Document the commands.

### Exercise 6 — Image workflow
1. Build two versions of the Chapter 1 app, `myapp:1.0` and `myapp:2.0` (change the `APP_VERSION` default).
2. Load both into the cluster.
3. Deploy `1.0`, verify with `curl` through port-forward, then update the Deployment to `2.0` with `kubectl set image` and verify again.
4. Observe what happens if you deploy `myapp:3.0` (which doesn't exist) and how to diagnose it.

### Exercise 7 — Generate, edit, apply
Use `--dry-run=client -o yaml` to generate manifests for: a Deployment (3 replicas), a Service (ClusterIP on port 80), and a Pod that runs `sleep 3600`. Combine them into a single file separated by `---`, apply it, and verify everything is running.

### Exercise 8 — Break and fix the kubeconfig
Make a copy of your kubeconfig, then deliberately corrupt the `server:` address of your current cluster. Observe the error, then repair it using **only** kind commands (no manual editing), and confirm `kubectl get nodes` works again.

### Exercise 9 — Build a personal "cluster health" script
Write a shell script `k8s-health.sh` that prints: current context, node readiness, count of non-running Pods across all namespaces, the last 5 warning events, and the result of an in-cluster curl smoke test. It should exit non-zero if any node isn't Ready.

### Exercise 10 — Challenge: Access a service through kind port mappings
With your `kind-dev` cluster (which has `extraPortMappings` for ports 80/443 on the control plane), deploy nginx and expose it via a **NodePort** service using a fixed nodePort. Work out which port mapping you'd need to add to reach it at `http://localhost:8090` **without** `kubectl port-forward`, recreate the cluster with that mapping, and prove it works.

---

## 3.13 Exercise Solutions

<details>
<summary><strong>Solution 1 — Concept check</strong></summary>

1. A **cluster** entry holds the API server address and CA; a **user** entry holds credentials; a **context** binds one cluster + one user (+ optional default namespace) and is what you switch between.
2. kind nodes are containers with their own container runtime and image store, isolated from the host's Docker. Docker Desktop's built-in cluster uses the same Docker engine as your host (for older single-node setups), so locally built images are directly visible.
3. `kubectl` is supported within ±1 minor version of the cluster's API server.
4. `export KUBECONFIG=/path/to/file` (or a colon-separated list) or `kubectl --kubeconfig /path/to/file ...`.
5. Any two of: no real cloud load balancers, node-local storage vs cloud disks, single machine's resources vs elastic scale, no cloud IAM integration, simplified networking, no multi-zone topology.
</details>

<details>
<summary><strong>Solution 2 — Compare the tools (sample commands)</strong></summary>

```bash
time kind create cluster --name cmp-kind
time k3d cluster create cmp-k3d

kubectl --context kind-cmp-kind get pods -n kube-system --no-headers | wc -l
kubectl --context k3d-cmp-k3d  get pods -n kube-system --no-headers | wc -l

kubectl --context kind-cmp-kind get sc
kubectl --context k3d-cmp-k3d  get sc

kubectl --context kind-cmp-kind version | grep Server
docker stats --no-stream --format 'table {{.Name}}\t{{.MemUsage}}'
```
Typical findings: k3d is fastest and lightest; kind uses `kindnet` and `standard` StorageClass; k3d uses flannel, `local-path` StorageClass, and includes Traefik.
Cleanup: `kind delete cluster --name cmp-kind; k3d cluster delete cmp-k3d`.
</details>

<details>
<summary><strong>Solution 3 — Config-as-code</strong></summary>

```yaml
kind: Cluster
apiVersion: kind.x-k8s.io/v1alpha4
name: lab
nodes:
  - role: control-plane
  - role: worker
  - role: worker
  - role: worker
    kubeadmConfigPatches:
      - |
        kind: JoinConfiguration
        nodeRegistration:
          kubeletExtraArgs:
            node-labels: "disk=ssd"
```
```bash
kind create cluster --config lab.yaml
kubectl get nodes --show-labels | grep disk=ssd
kubectl get nodes -l disk=ssd
kind delete cluster --name lab
```
</details>

<details>
<summary><strong>Solution 4 — Namespace ergonomics</strong></summary>

```bash
kubectl config set-context --current --namespace=kube-system
kubectl get pods
kubectl create namespace sandbox
kubectl config set-context --current --namespace=sandbox
kubectl create deployment demo --image=nginx:1.27
kubectl get deployment
kubectl config set-context --current --namespace=default
kubectl config view --minify | grep namespace
kubectl delete namespace sandbox
```
</details>

<details>
<summary><strong>Solution 5 — Merge kubeconfigs</strong></summary>

```bash
cp ~/.kube/config ~/.kube/config.bak
kind create cluster --name other
kind get kubeconfig --name other > ~/other.yaml

# Remove from the main file
kubectl config delete-context kind-other
kubectl config delete-cluster kind-other
kubectl config unset users.kind-other

# Use both by merging in memory
export KUBECONFIG=~/.kube/config:~/other.yaml
kubectl config get-contexts

# Or make it permanent
KUBECONFIG=~/.kube/config:~/other.yaml kubectl config view --flatten > /tmp/merged
mv /tmp/merged ~/.kube/config && chmod 600 ~/.kube/config
```
</details>

<details>
<summary><strong>Solution 6 — Image workflow</strong></summary>

```bash
cd ~/k8s-course/ch01-app
docker build -t myapp:1.0 .
sed -i.bak 's/"1.0.0"/"2.0.0"/' app.py        # (macOS/Linux) change default APP_VERSION
docker build -t myapp:2.0 .

kind load docker-image myapp:1.0 myapp:2.0 --name dev
kubectl create deployment myapp --image=myapp:1.0
kubectl port-forward deploy/myapp 8082:8080 &
curl localhost:8082          # version 1.0.0
kill %1

kubectl set image deployment/myapp myapp=myapp:2.0
kubectl rollout status deployment/myapp
kubectl port-forward deploy/myapp 8082:8080 &
curl localhost:8082          # version 2.0.0
kill %1

kubectl set image deployment/myapp myapp=myapp:3.0
kubectl get pods -l app=myapp          # new Pod: ErrImagePull -> ImagePullBackOff
kubectl describe pod -l app=myapp | tail -10
kubectl rollout undo deployment/myapp  # rolls back to 2.0
```
The old Pods stay up while the new one fails (rolling update safety). `describe` events show the failed pull. Chapter 6 covers rollbacks in depth.
</details>

<details>
<summary><strong>Solution 7 — Generate, edit, apply</strong></summary>

```bash
{
kubectl create deployment site --image=nginx:1.27 --replicas=3 --dry-run=client -o yaml
echo '---'
kubectl create service clusterip site --tcp=80:80 --dry-run=client -o yaml
echo '---'
kubectl run sleeper --image=busybox:1.36 --dry-run=client -o yaml -- sleep 3600
} > all.yaml

kubectl apply -f all.yaml
kubectl get deploy,svc,pod
kubectl delete -f all.yaml
```
Note: `create service clusterip site` selects `app=site`, matching the Deployment's Pod labels.
</details>

<details>
<summary><strong>Solution 8 — Break and fix the kubeconfig</strong></summary>

```bash
cp ~/.kube/config ~/.kube/config.bak
sed -i.tmp 's#server: https://127.0.0.1:[0-9]*#server: https://127.0.0.1:1#' ~/.kube/config
kubectl get nodes          # connection refused

kind export kubeconfig --name dev
kubectl get nodes          # works again
```
`kind export kubeconfig` rewrites the cluster and user entries with the correct server address.
</details>

<details>
<summary><strong>Solution 9 — Health script (sample)</strong></summary>

```bash
#!/usr/bin/env bash
set -uo pipefail

echo "== Context: $(kubectl config current-context)"

echo "== Nodes"
kubectl get nodes --no-headers
NOT_READY=$(kubectl get nodes --no-headers | awk '$2 != "Ready" {c++} END {print c+0}')

echo "== Non-running Pods"
kubectl get pods -A --no-headers | awk '$4 != "Running" && $4 != "Completed" {print}' | tee /tmp/bad-pods.txt
echo "count: $(wc -l < /tmp/bad-pods.txt)"

echo "== Last 5 warnings"
kubectl get events -A --field-selector type=Warning --sort-by=.lastTimestamp | tail -5

echo "== Smoke test"
kubectl create deployment hc-smoke --image=nginx:1.27 >/dev/null
kubectl rollout status deployment/hc-smoke --timeout=90s >/dev/null
kubectl expose deployment hc-smoke --port=80 >/dev/null
kubectl run hc-curl --rm -i --restart=Never --image=curlimages/curl -- \
  curl -s -o /dev/null -w "HTTP %{http_code}\n" http://hc-smoke
kubectl delete service,deployment hc-smoke >/dev/null

[ "$NOT_READY" -eq 0 ] || { echo "Nodes not Ready: $NOT_READY"; exit 1; }
```
</details>

<details>
<summary><strong>Solution 10 — Access a Service through kind port mappings</strong></summary>

Add a mapping in the kind config for the control-plane (or any) node from host port 8090 to a chosen NodePort, e.g. 30080:

```yaml
extraPortMappings:
  - containerPort: 30080
    hostPort: 8090
    protocol: TCP
```
Recreate the cluster, then:
```bash
kubectl create deployment web --image=nginx:1.27
kubectl create service nodeport web --tcp=80:80 --node-port=30080 --dry-run=client -o yaml \
  | kubectl apply -f -          # (or write the YAML and set nodePort: 30080)
curl http://localhost:8090
```
Tip: `kubectl create service nodeport` selects `app=web`, which matches the Deployment created with `kubectl create deployment web`. The `kube-proxy` on every node forwards NodePort traffic, and kind's port mapping connects your laptop's `8090` to that node's `30080`.
</details>

---

## 3.14 Quick Reference Cheat Sheet

```bash
# ----- Install / setup -----
kubectl version --client
source <(kubectl completion bash); alias k=kubectl

# ----- kind -----
kind create cluster [--name n] [--config f.yaml] [--image kindest/node:vX.Y.Z]
kind get clusters | kind get nodes --name n
kind load docker-image img:tag --name n
kind export kubeconfig --name n
kind delete cluster --name n

# ----- minikube -----
minikube start [-p profile] [--driver=docker] [--nodes=2]
minikube status | stop | delete [-p profile]
minikube addons list | enable <addon>
minikube image load img:tag
minikube service <svc> --url ; minikube tunnel ; minikube dashboard

# ----- k3d -----
k3d cluster create n --servers 1 --agents 2 -p "8080:80@loadbalancer"
k3d cluster list | stop n | start n | delete n
k3d image import img:tag -c n

# ----- kubeconfig & contexts -----
kubectl config get-contexts
kubectl config current-context
kubectl config use-context <ctx>
kubectl config set-context --current --namespace=<ns>
kubectl config view --minify
kubectl --context <ctx> -n <ns> get pods
kubectx | kubens

# ----- health checks -----
kubectl get nodes -o wide
kubectl get pods -A
kubectl get --raw='/readyz?verbose'
kubectl get events -A --sort-by=.lastTimestamp
kubectl top nodes

# ----- productivity -----
kubectl create deployment x --image=nginx --dry-run=client -o yaml > x.yaml
kubectl apply -f x.yaml ; kubectl diff -f x.yaml ; kubectl delete -f x.yaml
kubectl port-forward deploy/x 8080:80
kubectl logs -f deploy/x ; kubectl exec -it deploy/x -- sh
```

---

## 3.15 Chapter Summary

- You can run real, conformant Kubernetes locally with **kind**, **minikube**, **k3d**, or **Docker Desktop**. Pick by fidelity, resources, and convenience. All use the same `kubectl` and YAML.
- `kubectl` is installed separately from clusters and must be within ±1 minor version of the API server. Shell completion and an alias will save you thousands of keystrokes.
- A **kubeconfig** stores clusters, users, and contexts. The **current context** decides where every command runs, so always know it, especially with more than one cluster.
- **Health checks** (nodes, system Pods, `readyz`, events, a smoke test) confirm a cluster works end to end.
- Local clusters can't see your host's images by default: load them (`kind load`, `minikube image load`, `k3d image import`) and use explicit tags.
- `port-forward` is the universal way to reach an app for debugging; `--dry-run=client -o yaml` is the fastest way to generate manifests.
- Treat local clusters as **disposable and reproducible**: keep configs in files, and rebuild freely.

---

## 3.16 Self-Assessment Quiz

**1.** Which command shows the cluster your `kubectl` is currently targeting?
A) `kubectl cluster-list`  B) `kubectl config current-context`  C) `kubectl get clusters`  D) `kubectl whoami`

**2.** A kind cluster named `dev` will have which context name by default?
A) `dev`  B) `kind`  C) `kind-dev`  D) `k8s-dev`

**3.** You built `myapp:1.0` locally with Docker, deployed it to a kind cluster, and see `ImagePullBackOff`. What is the most likely fix?

**4.** True or false: `kubectl config view` shows raw secrets by default.

**5.** Which flag generates YAML without creating anything?
A) `--dry-run=client -o yaml`  B) `--preview`  C) `--yaml-only`  D) `--simulate`

**6.** Why is the `:latest` tag problematic with locally loaded images?

**7.** Which tool is *lightest on resources* and starts fastest: kind, minikube, or k3d?

**8.** What does `kubectl config set-context --current --namespace=dev` change?

**9.** Name three checks you'd run to confirm a new cluster is healthy.

**10.** What does `kubectl port-forward` do, and does it require a Service?

<details>
<summary><strong>Answers</strong></summary>

1. **B**.
2. **C**.
3. Load the image into the cluster (`kind load docker-image myapp:1.0 --name dev`), keeping a non-`latest` tag; then restart the Deployment.
4. **False.** Secrets/certificate data is redacted; add `--raw` to reveal it.
5. **A**.
6. `latest` defaults to `imagePullPolicy: Always`, so Kubernetes tries to pull from a registry instead of using the locally loaded copy.
7. **k3d** (k3s is a lightweight distribution).
8. It sets the default namespace for the current context in your kubeconfig, so commands without `-n` target `dev`.
9. Any three of: `kubectl get nodes` (all Ready), `kubectl get pods -A` (system Pods running), `/readyz?verbose`, recent events, `kubectl top nodes`, a smoke-test Deployment + Service + curl.
10. It creates a tunnel from a local port to a Pod (or resource) via the API server; it doesn't need a Service.
</details>

---

## 3.17 Further Reading

- Install tools: <https://kubernetes.io/docs/tasks/tools/>
- kind: <https://kind.sigs.k8s.io/>
- minikube: <https://minikube.sigs.k8s.io/docs/>
- k3d: <https://k3d.io/> and k3s: <https://k3s.io/>
- Organizing cluster access with kubeconfig: <https://kubernetes.io/docs/concepts/configuration/organize-cluster-access-kubeconfig/>
- kubectl cheat sheet (official): <https://kubernetes.io/docs/reference/kubectl/quick-reference/>
- k9s: <https://k9scli.io/> · kubectx/kubens: <https://github.com/ahmetb/kubectx> · stern: <https://github.com/stern/stern>

---

## Cleanup Checklist (before Chapter 4)

- [ ] `kubectl config current-context` shows `kind-dev`
- [ ] `kubectl get nodes` shows all nodes `Ready`
- [ ] Extra clusters (k3d/minikube/others) deleted if you don't need them
- [ ] `kubectl` completion and the `k` alias work in a new terminal
- [ ] `kind-dev.yaml` saved in `~/k8s-course/ch03/`

**Next up → Chapter 4: kubectl Essentials and the Declarative Model**
