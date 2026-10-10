# Chapter 2: Kubernetes Architecture

> **Part 1 — Foundations** | Estimated time: 4–5 hours | Level: Beginner → Intermediate

## What you will learn

By the end of this chapter you will be able to:

- Draw and explain the architecture of a Kubernetes cluster
- Describe the role of every control plane and node component
- Trace what happens, step by step, when you run `kubectl create deployment`
- Explain the API server request pipeline (authentication → authorization → admission → persistence)
- Understand the watch/reconcile pattern that drives every controller
- Explain the CRI, CNI, and CSI extension interfaces
- Describe high-availability control plane topologies
- Explore, break, and repair a real multi-node cluster (using kind)

## Prerequisites

- Chapter 1 completed (containers, Docker)
- Docker running on your machine (needed for kind in this chapter's labs)
- `kubectl` and `kind` installed (Chapter 3 covers installation in more detail; quick install steps are given in the lab below)

---

## 2.1 The Big Picture

A Kubernetes **cluster** is a set of machines (physical or virtual) split into two roles:

- **Control plane** — the "brain". Makes global decisions (scheduling, responding to failures) and stores the cluster's desired and current state.
- **Worker nodes** — the "muscle". Run your application containers.

```
                         ┌───────────────────────── CONTROL PLANE ─────────────────────────┐
                         │                                                                  │
   kubectl / CI / UI     │   ┌──────────────┐        ┌────────────┐                         │
  ─────────────────────► │   │ kube-        │◄──────►│   etcd     │  (cluster database)     │
        HTTPS (6443)     │   │ apiserver    │        └────────────┘                         │
                         │   └──────┬───────┘                                               │
                         │          │  watch / update                                       │
                         │   ┌──────┴────────┐   ┌───────────────────────┐  ┌───────────┐  │
                         │   │ kube-scheduler│   │ kube-controller-      │  │ cloud-    │  │
                         │   │               │   │ manager               │  │ controller│  │
                         │   └───────────────┘   └───────────────────────┘  │ -manager  │  │
                         │                                                    └───────────┘  │
                         └──────────────────────────────┬───────────────────────────────────┘
                                                        │ (all nodes talk to the API server)
              ┌─────────────────────────────────────────┼──────────────────────────────┐
              ▼                                         ▼                              ▼
   ┌───────────────────── NODE 1 ────┐      ┌──────────────── NODE 2 ────┐     ┌──── NODE N ────┐
   │ kubelet   kube-proxy            │      │ kubelet   kube-proxy       │     │      ...       │
   │ container runtime (containerd)  │      │ container runtime          │     │                │
   │ ┌─────┐ ┌─────┐ ┌─────┐         │      │ ┌─────┐ ┌─────┐            │     │                │
   │ │Pod A│ │Pod B│ │Pod C│         │      │ │Pod D│ │Pod E│            │     │                │
   │ └─────┘ └─────┘ └─────┘         │      │ └─────┘ └─────┘            │     │                │
   └─────────────────────────────────┘      └────────────────────────────┘     └────────────────┘
```

**Three golden rules of the architecture:**

1. **The API server is the only component that talks to etcd.** Everything else talks to the API server.
2. **Components never call each other directly.** They communicate through the API server by *watching* objects and *updating* them (a hub-and-spoke model).
3. **Everything is a controller loop.** Each component observes state, compares with desired state, and takes action to close the gap.

---

## 2.2 Control Plane Components

### 2.2.1 kube-apiserver — the front door

The API server exposes the **Kubernetes API** (a RESTful HTTP API, served over TLS, default port `6443`). It is the central hub for everything.

**Responsibilities**

- Serves the REST API for `kubectl`, controllers, kubelets, and other clients
- **Authenticates** who is calling, **authorizes** what they may do, and runs **admission control**
- **Validates** objects against their schemas
- Persists state to **etcd** (the only component allowed to do so)
- Provides the **watch** mechanism so clients get real-time change notifications
- Is **stateless** and horizontally scalable: run several behind a load balancer for HA

**The request pipeline**

```
 Client request (e.g., POST /apis/apps/v1/namespaces/default/deployments)
        │
        ▼
 ┌─────────────────┐
 │ 1. Authentication│  Who are you? (client certs, tokens, OIDC, ServiceAccount JWTs)
 └────────┬────────┘
          ▼
 ┌─────────────────┐
 │ 2. Authorization │  Are you allowed to do this? (RBAC, Node, Webhook)
 └────────┬────────┘
          ▼
 ┌────────────────────┐
 │ 3. Mutating        │  Can modify the object (e.g., inject defaults, sidecars)
 │    admission       │
 └────────┬───────────┘
          ▼
 ┌─────────────────┐
 │ 4. Schema       │  Is the object valid?
 │    validation   │
 └────────┬────────┘
          ▼
 ┌────────────────────┐
 │ 5. Validating      │  Final policy checks (e.g., Pod Security, quotas, policies)
 │    admission       │
 └────────┬───────────┘
          ▼
 ┌─────────────────┐
 │ 6. Persist to   │  Write to etcd, then return response
 │    etcd         │
 └─────────────────┘
```

**API structure**

| Concept | Example | Notes |
|---|---|---|
| **API group** | `apps`, `batch`, `networking.k8s.io` | Groups related resources; the *core* group has no name |
| **Version** | `v1`, `v1beta1` | Stability level of the API |
| **Resource** | `pods`, `deployments` | The REST collection |
| **Kind** | `Pod`, `Deployment` | The object type in YAML |
| **Core path** | `/api/v1/namespaces/default/pods` | Core group |
| **Named group path** | `/apis/apps/v1/namespaces/default/deployments` | Everything else |

`apiVersion` in YAML is `group/version` (or just `v1` for the core group), e.g. `apps/v1`.

**Optimistic concurrency:** Every object has a `resourceVersion`. If two clients update the same object, the second gets a conflict error and must re-read and retry. This avoids lost updates without locks.

**Watch:** Clients open a long-lived HTTP connection (`?watch=true`) and receive `ADDED`, `MODIFIED`, `DELETED` events. Controllers use watches (through *informers* with local caches) instead of polling.

---

### 2.2.2 etcd — the cluster's memory

etcd is a **distributed, consistent key-value store** and the single source of truth for cluster state (all objects: Pods, Secrets, ConfigMaps, and so on).

- Uses the **Raft** consensus algorithm: writes need agreement from a **majority (quorum)** of members
- Run **odd numbers** of members (1, 3, 5) — 3 members tolerate 1 failure, 5 tolerate 2
- Stores objects under keys like `/registry/pods/default/mypod`
- Is latency-sensitive: use fast SSDs and low-latency networking
- **Back it up regularly.** Losing etcd without a backup means losing the cluster's state (your running containers may continue for a while, but you cannot manage them)

| Cluster size (members) | Quorum | Failures tolerated |
|---|---|---|
| 1 | 1 | 0 |
| 3 | 2 | 1 |
| 5 | 3 | 2 |
| 4 | 3 | 1 (no better than 3!) |

> **Security:** etcd contains all Secrets. Restrict access, use TLS, and consider encryption at rest (Chapter 9 and 18).

---

### 2.2.3 kube-scheduler — the matchmaker

The scheduler watches for **Pods with no assigned node** (`spec.nodeName` is empty) and picks the best node for each.

**Two-phase algorithm**

1. **Filtering** — remove nodes that *cannot* run the Pod (not enough CPU/memory, taints not tolerated, node selectors that don't match, ports unavailable, volume zone constraints…)
2. **Scoring** — rank the remaining nodes (spread, resource balance, affinity preferences, image locality…) and choose the highest score

Then it **binds** the Pod by writing the chosen node name to the Pod via the API server.

> The scheduler does **not** start the Pod. It only decides *where*. The kubelet on that node does the rest.

(Chapter 14 covers scheduling in depth.)

---

### 2.2.4 kube-controller-manager — the reconcilers

A single binary that runs many **controllers**, each a control loop watching a type of object and driving actual state toward desired state.

| Controller | What it does |
|---|---|
| **Node controller** | Watches node health; marks nodes `NotReady`/`Unknown`; triggers eviction of Pods from failed nodes |
| **ReplicaSet controller** | Ensures the right number of Pod replicas exist |
| **Deployment controller** | Manages ReplicaSets to perform rolling updates and rollbacks |
| **StatefulSet / DaemonSet controllers** | Manage those workload types |
| **Job / CronJob controllers** | Run Pods to completion, on schedules |
| **EndpointSlice controller** | Tracks which Pods back each Service |
| **ServiceAccount / token controllers** | Create default accounts and tokens |
| **Namespace controller** | Cleans up when namespaces are deleted |
| **PV/PVC controllers** | Bind volumes to claims |
| **Garbage collector** | Deletes dependent objects via `ownerReferences` |

**The control loop pattern (pseudo-code)**

```
loop forever:
    desired = read spec from API server
    actual  = observe current state
    if desired != actual:
        take action to move actual toward desired
        update status
```

### 2.2.5 cloud-controller-manager (optional)

Runs cloud-provider-specific controllers, separating cloud logic from core Kubernetes:

- **Node controller** — checks with the cloud if a deleted VM was removed
- **Route controller** — sets up cloud network routes
- **Service controller** — creates/updates cloud load balancers for `type: LoadBalancer` Services

Present in managed clusters (EKS, GKE, AKS) and clusters on cloud VMs; absent in local clusters like kind/minikube.

### 2.2.6 Leader election

You can run several copies of the scheduler and controller manager for high availability, but only **one is active** at a time. They coordinate via **Lease** objects in the `kube-system` namespace. If the leader dies, another takes over within seconds. (You'll see this in the lab.)

---

## 2.3 Node Components

Every worker node (and control plane node, in practice) runs these:

### 2.3.1 kubelet — the node agent

The kubelet is the primary agent on each node. It:

- **Registers** the node with the API server
- **Watches** for Pods assigned to its node
- **Instructs the container runtime** (via CRI) to pull images and start/stop containers
- Runs **probes** (liveness, readiness, startup) and reports health
- **Mounts volumes**, injects Secrets and ConfigMaps
- Reports **node and Pod status** and resource usage back to the API server
- Sends **heartbeats** (Node status updates and `Lease` objects in `kube-node-lease`)
- Runs **static Pods** defined by files on disk (how kubeadm runs the control plane)

> The kubelet is **not** run as a container in most setups. It's a systemd service on the host. It only manages containers created by Kubernetes.

### 2.3.2 Container runtime

The software that actually runs containers, accessed through the **Container Runtime Interface (CRI)**.

| Runtime | Notes |
|---|---|
| **containerd** | Most common default (used by EKS, GKE, AKS, kind, k3s) |
| **CRI-O** | Lightweight runtime built specifically for Kubernetes (default in OpenShift) |
| **Docker Engine** | Direct support (`dockershim`) removed in Kubernetes 1.24; it can still be used through the external `cri-dockerd` adapter |

Images built with Docker remain fully compatible (OCI standard). Under containerd, `crictl` is the CLI for debugging containers at the node level (instead of `docker ps`).

### 2.3.3 kube-proxy — Service networking

Runs on every node and programs the node's network rules so that traffic to a **Service** IP is forwarded to one of its backing Pods.

- Watches Services and EndpointSlices via the API server
- Modes: **iptables** (common default), **IPVS** (better at large scale), and **nftables** (newer)
- Some CNI plugins (like Cilium) can replace kube-proxy entirely using eBPF

(Chapter 7 and 20 go deeper.)

---

## 2.4 Add-ons

Add-ons are cluster features implemented as regular Kubernetes workloads (usually in `kube-system`).

| Add-on | Purpose | Required? |
|---|---|---|
| **CoreDNS** | Cluster DNS: resolves Service and Pod names | Practically yes |
| **CNI plugin** (Calico, Cilium, Flannel…) | Pod networking | **Yes** — nodes stay `NotReady` without one |
| **metrics-server** | Resource metrics for `kubectl top` and HPA | For autoscaling |
| **Ingress controller / Gateway** | Route external HTTP(S) traffic | For web exposure |
| **Dashboard / Lens / k9s** | UIs | Optional |
| **Logging / monitoring agents** | Fluent Bit, Prometheus, etc. | Recommended |

---

## 2.5 The Three Extension Interfaces

Kubernetes is pluggable through standard interfaces, so vendors can integrate without modifying core code.

| Interface | Full name | Plugs in | Examples |
|---|---|---|---|
| **CRI** | Container Runtime Interface | Container runtimes | containerd, CRI-O |
| **CNI** | Container Network Interface | Pod networking | Calico, Cilium, Flannel, Weave |
| **CSI** | Container Storage Interface | Storage systems | AWS EBS CSI, Ceph, Longhorn |

```
 kubelet ──CRI──► containerd ──► runc ──► containers
    │
    ├────CNI────► network plugin (sets up Pod IP, routes)
    │
    └────CSI────► storage driver (attach / mount volumes)
```

---

## 2.6 Kubernetes Objects: The Data Model

Everything you create is an **object** stored in etcd. Nearly all objects share this structure:

```yaml
apiVersion: apps/v1          # API group/version
kind: Deployment             # Object type
metadata:                    # Identity and organization
  name: web
  namespace: default
  labels: { app: web }
  annotations: {}
  # Auto-populated by the system:
  # uid, resourceVersion, generation, creationTimestamp,
  # ownerReferences, finalizers, managedFields
spec:                        # DESIRED state (you write this)
  replicas: 3
  # ...
status:                      # ACTUAL state (controllers write this)
  readyReplicas: 3
```

**Key ideas**

| Field | Meaning |
|---|---|
| `spec` | What you *want* |
| `status` | What *is* (owned by the system; do not edit) |
| `metadata.name` | Unique within a namespace and kind |
| `metadata.uid` | Unique across the cluster's lifetime |
| `labels` | Key/value tags used by selectors to group objects |
| `annotations` | Non-identifying metadata (tools, notes) |
| `ownerReferences` | Links a child to its parent (Pod → ReplicaSet → Deployment) for garbage collection |
| `finalizers` | Blockers that must be cleared before deletion completes |
| `resourceVersion` | Used for optimistic concurrency and watches |
| `generation` | Increments when `spec` changes |

**Namespaced vs cluster-scoped:** Pods, Deployments, and Services live in a namespace. Nodes, PersistentVolumes, and Namespaces themselves are cluster-scoped.

---

## 2.7 End-to-End Walk-Through: What Happens When You Run `kubectl create deployment`?

```bash
kubectl create deployment web --image=nginx:1.27 --replicas=3
```

```
 1  kubectl ─────────────► kube-apiserver          Authenticate, authorize, admit, validate
 2                          kube-apiserver ──────► etcd     Deployment "web" stored
 3  Deployment controller ◄─ watch event ─────────           Sees new Deployment
 4  Deployment controller ──► API server                     Creates a ReplicaSet (replicas=3)
 5  ReplicaSet controller ◄─ watch event                     Sees new ReplicaSet
 6  ReplicaSet controller ──► API server                     Creates 3 Pod objects (no node yet: Pending)
 7  Scheduler ◄────────────── watch: unscheduled Pods
 8  Scheduler ──────────────► API server                     Binds each Pod to a chosen node
 9  kubelet (on that node) ◄─ watch: Pods for my node
10  kubelet ────CRI────────► containerd                     Pull image, create + start containers
11  kubelet ────CNI────────►  network plugin                Pod gets an IP
12  kubelet ──────────────► API server                       Updates Pod status → Running
13  ReplicaSet/Deployment controllers                        Update status.readyReplicas = 3
```

**Ownership chain created:**

```
Deployment web
   └── ReplicaSet web-7d9c6f5b8
          ├── Pod web-7d9c6f5b8-abcde
          ├── Pod web-7d9c6f5b8-fghij
          └── Pod web-7d9c6f5b8-klmno
```

**Insight:** no component "commands" another. Each one reacts to state changes it sees through the API server. This makes the system resilient and loosely coupled. If the scheduler is down, Pods simply stay `Pending` until it returns, and nothing else breaks.

---

## 2.8 Networking Model and Communication Paths

### The Kubernetes network model (rules every CNI must satisfy)

1. Every Pod gets its **own unique IP address**
2. **Pods can talk to all other Pods** on any node without NAT
3. **Agents on a node** (kubelet, system daemons) can talk to all Pods on that node

### Component communication and default ports

| From → To | Port | Purpose |
|---|---|---|
| Clients / kubelets / controllers → **kube-apiserver** | 6443 | Main API (HTTPS) |
| kube-apiserver → **etcd** | 2379 | Client requests |
| etcd ↔ etcd | 2380 | Peer (Raft) communication |
| kube-apiserver → **kubelet** | 10250 | Logs, `exec`, port-forward, metrics |
| Control plane → **kube-scheduler** | 10259 | Secure metrics/health |
| Control plane → **kube-controller-manager** | 10257 | Secure metrics/health |
| **kube-proxy** health | 10256 | Health check |
| External → **NodePort** Services | 30000–32767 | Default NodePort range |

> Interesting detail: when you run `kubectl logs` or `kubectl exec`, your request goes to the API server, which then connects to the **kubelet** on the Pod's node (port 10250) and streams the result back.

---

## 2.9 Security Fundamentals of the Architecture

- All control plane traffic uses **TLS**. kubeadm clusters keep certificates in `/etc/kubernetes/pki`
- The API server verifies clients via **client certificates, bearer tokens, or OIDC**
- Kubelets authenticate to the API server and the API server authenticates to kubelets
- The **Node authorizer** and **NodeRestriction** admission plugin limit each kubelet to only its own node's objects
- `kubeconfig` files hold cluster address, credentials, and contexts; protect them like passwords
- Protect **etcd** as the crown jewel

(Full treatment in Chapters 17–19.)

---

## 2.10 Static Pods and How the Control Plane Runs

In clusters built with **kubeadm** (and kind), control plane components run as **static Pods**: the kubelet reads Pod manifest files from a directory (default `/etc/kubernetes/manifests`) and runs them directly, even before an API server exists.

```
/etc/kubernetes/manifests/
    etcd.yaml
    kube-apiserver.yaml
    kube-controller-manager.yaml
    kube-scheduler.yaml
```

- Kubelet restarts them if they crash
- Editing a file changes the running component (the kubelet notices and recreates the Pod)
- Moving a file out of the directory **stops** that component (we'll use this in the lab!)
- The API server shows a read-only "mirror Pod" for each static Pod, named `<component>-<nodename>`

**Other ways clusters run the control plane:** as systemd services ("the hard way"), or fully hidden and managed by a cloud provider (EKS/GKE/AKS: you never see the control plane nodes).

---

## 2.11 High Availability (HA) Architectures

**Why HA:** A single control plane node is a single point of failure for *management* (running workloads keep running, but you can't schedule, scale, or heal).

### Stacked etcd topology

etcd runs on the same nodes as the control plane components.

```
                    ┌── Load Balancer (:6443) ──┐
                    ▼             ▼             ▼
           ┌──────────────┐┌──────────────┐┌──────────────┐
           │ CP node 1    ││ CP node 2    ││ CP node 3    │
           │ apiserver    ││ apiserver    ││ apiserver    │
           │ scheduler    ││ scheduler    ││ scheduler    │
           │ ctrl-manager ││ ctrl-manager ││ ctrl-manager │
           │ etcd  ◄──────┼┼──► etcd ◄────┼┼──► etcd      │
           └──────────────┘└──────────────┘└──────────────┘
```

- ✔ Simpler, fewer machines
- ✘ Losing a node loses both a control plane instance *and* an etcd member

### External etcd topology

etcd runs on its own dedicated machines.

- ✔ Better isolation and independent scaling
- ✘ More machines and operational work

**HA rules of thumb**

- 3 control plane nodes is the common minimum for production
- Put a **load balancer** (or virtual IP) in front of the API servers
- Spread nodes across **failure domains** (availability zones)
- Scheduler and controller-manager use **leader election** (one active, others standby)
- API servers are all active simultaneously
- Regularly back up etcd
- Managed services (EKS/GKE/AKS) handle all this for you

---

## 2.12 Node Lifecycle and Health

1. Kubelet registers the node; the node becomes `Ready` once the runtime and CNI are working
2. Every ~10 seconds the kubelet updates its `Lease` in `kube-node-lease` (a lightweight heartbeat); it also updates node status periodically
3. If the node controller stops seeing heartbeats for its grace period (default ~40 seconds), the node becomes `NotReady`/`Unknown` and gets `node.kubernetes.io/unreachable` / `not-ready` **taints**
4. Pods tolerate those taints for a default of **300 seconds (5 minutes)**, after which they're evicted and rescheduled elsewhere by their controllers

> This is why Pod recovery after a node crash isn't instant by default. You can tune it (tolerations, probes) — covered in Chapters 5 and 14.

---

## 2.13 Hands-On Lab: Explore a Real Cluster with kind

**kind** (Kubernetes IN Docker) runs each Kubernetes "node" as a Docker container. It's perfect for learning multi-node clusters on a laptop.

### Lab 2.13.1 — Install the tools

```bash
# kubectl — see https://kubernetes.io/docs/tasks/tools/
# kind — see https://kind.sigs.k8s.io/docs/user/quick-start/

# macOS (Homebrew)
brew install kubectl kind

# Linux (example for amd64; check the docs for the latest version)
curl -Lo ./kind https://kind.sigs.k8s.io/dl/latest/kind-linux-amd64
chmod +x ./kind && sudo mv ./kind /usr/local/bin/kind
# kubectl: follow the official install instructions for your distro

# Verify
kubectl version --client
kind version
docker ps       # Docker must be running
```

### Lab 2.13.2 — Create a multi-node cluster

```bash
mkdir -p ~/k8s-course/ch02 && cd ~/k8s-course/ch02
```

**`kind-config.yaml`**

```yaml
kind: Cluster
apiVersion: kind.x-k8s.io/v1alpha4
nodes:
  - role: control-plane
  - role: worker
  - role: worker
```

```bash
kind create cluster --name k8s-arch --config kind-config.yaml

# Verify
kubectl cluster-info --context kind-k8s-arch
kubectl get nodes -o wide
docker ps --format 'table {{.Names}}\t{{.Image}}\t{{.Status}}'
```

You should see **three containers** (one control plane, two workers) and three nodes in `Ready` state. Each Docker container *is* a Kubernetes node.

---

### Lab 2.13.3 — Meet the control plane components

```bash
# Everything that runs in the kube-system namespace
kubectl get pods -n kube-system -o wide
```

Identify each of these and note which node it runs on:

| Pod name pattern | Component |
|---|---|
| `etcd-k8s-arch-control-plane` | etcd |
| `kube-apiserver-...` | API server |
| `kube-scheduler-...` | Scheduler |
| `kube-controller-manager-...` | Controller manager |
| `coredns-...` (2 replicas) | Cluster DNS |
| `kube-proxy-...` (one per node) | Service networking (DaemonSet) |
| `kindnet-...` (one per node) | CNI plugin used by kind |

```bash
# Details of a component
kubectl -n kube-system describe pod kube-apiserver-k8s-arch-control-plane | head -60

# Which controllers are DaemonSets vs Deployments?
kubectl get daemonset,deployment -n kube-system
```

Note that the control plane Pods have names ending with the node name. Those are the **mirror Pods** of static Pods.

---

### Lab 2.13.4 — Health endpoints of the API server

```bash
kubectl get --raw /healthz
kubectl get --raw '/readyz?verbose' | head -30
kubectl get --raw /livez
kubectl get --raw /version
```

`readyz?verbose` lists individual checks (including etcd). This is what load balancers use to decide whether an API server should receive traffic.

---

### Lab 2.13.5 — Look inside the control plane node

```bash
# Enter the control plane "node" (it's a container)
docker exec -it k8s-arch-control-plane bash
```

Inside the node:

```bash
# 1. The static Pod manifests
ls /etc/kubernetes/manifests

# 2. The certificates
ls /etc/kubernetes/pki
ls /etc/kubernetes/pki/etcd

# 3. Kubelet is a host service (not a Pod)
systemctl status kubelet --no-pager | head -15
ls /var/lib/kubelet
cat /var/lib/kubelet/config.yaml | head -30

# 4. Containers via the CRI (not Docker!)
crictl ps
crictl images | head

# 5. The API server's command line flags
ps aux | grep kube-apiserver | tr ' ' '\n' | grep -- '--' | head -30

# 6. Look at a manifest
cat /etc/kubernetes/manifests/kube-scheduler.yaml

exit
```

**Observe:** `crictl ps` shows the same components as `kubectl get pods -n kube-system`, but from the runtime's viewpoint. `docker ps` on the host shows only the kind node containers, not the Pods inside them.

---

### Lab 2.13.6 — Explore the API

```bash
# All resource types, their API groups, and whether they're namespaced
kubectl api-resources | head -40
kubectl api-resources --namespaced=false        # cluster-scoped
kubectl api-versions

# Built-in documentation for any field
kubectl explain pod
kubectl explain pod.spec.containers
kubectl explain deployment.spec.strategy --recursive | head -30

# Raw REST access through the API server
kubectl get --raw /api/v1/namespaces/kube-system/pods | head -c 600; echo
kubectl get --raw /apis | head -c 600; echo
```

**Run a local API proxy and use `curl`:**

```bash
kubectl proxy --port=8001 &
curl -s http://localhost:8001/api/v1/nodes | head -30
curl -s http://localhost:8001/apis/apps/v1/namespaces/kube-system/deployments | head -30
kill %1            # stop the proxy
```

**See exactly what kubectl does (verbose logging):**

```bash
kubectl get pods -n kube-system -v=6      # shows HTTP requests
kubectl get pods -n kube-system -v=8      # shows headers and response bodies (more detail)
```

You'll see `GET https://127.0.0.1:.../api/v1/namespaces/kube-system/pods`. That's all `kubectl` is: an HTTP client for the API.

---

### Lab 2.13.7 — Watch the whole pipeline in action

Open **two terminals**.

**Terminal 1 — watch events and Pods:**

```bash
kubectl get events --watch --sort-by=.lastTimestamp &
kubectl get pods -o wide --watch
```

**Terminal 2 — create a Deployment:**

```bash
kubectl create deployment web --image=nginx:1.27 --replicas=3
```

Watch Terminal 1 and map each event to a step from Section 2.7:

- `ScalingReplicaSet` → Deployment controller creating a ReplicaSet
- `SuccessfulCreate` → ReplicaSet controller creating Pods
- `Scheduled` → scheduler assigning a node
- `Pulling` / `Pulled` / `Created` / `Started` → kubelet + runtime

```bash
# Inspect the ownership chain
kubectl get deployment,replicaset,pods -l app=web
kubectl get pod -l app=web -o jsonpath='{.items[0].metadata.ownerReferences}'; echo
kubectl get rs -l app=web -o jsonpath='{.items[0].metadata.ownerReferences}'; echo

# Look at status vs spec
kubectl get deployment web -o yaml | less
```

Stop the watches when finished (`Ctrl+C`, and `kill %1` for the background events watch).

---

### Lab 2.13.8 — Self-healing in action

```bash
# Delete one Pod; the ReplicaSet controller notices and replaces it
kubectl get pods -l app=web
kubectl delete pod $(kubectl get pod -l app=web -o name | head -1)
kubectl get pods -l app=web      # a new Pod appears, still 3 total
```

**Which controller did that?** The ReplicaSet controller. It saw `actual (2) != desired (3)` and created a Pod.

---

### Lab 2.13.9 — Leader election and heartbeats

```bash
# Leases show which instance is leader
kubectl get lease -n kube-system
kubectl get lease kube-scheduler -n kube-system -o yaml | grep -E 'holderIdentity|renewTime'
kubectl get lease kube-controller-manager -n kube-system -o yaml | grep -E 'holderIdentity|renewTime'

# Node heartbeats
kubectl get lease -n kube-node-lease
kubectl get lease k8s-arch-worker -n kube-node-lease -o jsonpath='{.spec.renewTime}'; echo
sleep 15
kubectl get lease k8s-arch-worker -n kube-node-lease -o jsonpath='{.spec.renewTime}'; echo   # updated
```

---

### Lab 2.13.10 — Peek into etcd

```bash
kubectl -n kube-system exec etcd-k8s-arch-control-plane -- etcdctl \
  --endpoints=https://127.0.0.1:2379 \
  --cacert=/etc/kubernetes/pki/etcd/ca.crt \
  --cert=/etc/kubernetes/pki/etcd/server.crt \
  --key=/etc/kubernetes/pki/etcd/server.key \
  get /registry/deployments/default/web --keys-only

# List a sample of all keys
kubectl -n kube-system exec etcd-k8s-arch-control-plane -- etcdctl \
  --endpoints=https://127.0.0.1:2379 \
  --cacert=/etc/kubernetes/pki/etcd/ca.crt \
  --cert=/etc/kubernetes/pki/etcd/server.crt \
  --key=/etc/kubernetes/pki/etcd/server.key \
  get /registry --prefix --keys-only | head -30

# Cluster member info
kubectl -n kube-system exec etcd-k8s-arch-control-plane -- etcdctl \
  --endpoints=https://127.0.0.1:2379 \
  --cacert=/etc/kubernetes/pki/etcd/ca.crt \
  --cert=/etc/kubernetes/pki/etcd/server.crt \
  --key=/etc/kubernetes/pki/etcd/server.key \
  member list -w table
```

You will see keys like `/registry/pods/default/web-...`, confirming that etcd holds every object. (Values are stored in a binary format. Never write to etcd directly.)

---

### Lab 2.13.11 — Break the scheduler (and see why the design is resilient)

```bash
# Stop the scheduler by moving its static Pod manifest out of the watched directory
docker exec k8s-arch-control-plane mv /etc/kubernetes/manifests/kube-scheduler.yaml /tmp/

# After ~20 seconds the scheduler Pod disappears
kubectl get pods -n kube-system | grep scheduler

# Create a new Pod
kubectl run unscheduled --image=nginx:1.27
kubectl get pod unscheduled -o wide         # STATUS: Pending, NODE: <none>
kubectl describe pod unscheduled | tail -8  # no "Scheduled" event

# Existing Pods are unaffected
kubectl get pods -l app=web
```

Now **restore** the scheduler:

```bash
docker exec k8s-arch-control-plane mv /tmp/kube-scheduler.yaml /etc/kubernetes/manifests/

# Wait ~30 seconds, then:
kubectl get pods -n kube-system | grep scheduler
kubectl get pod unscheduled -o wide         # now Running on a node
```

**Lesson:** the pending Pod was scheduled the moment the scheduler returned. It kept watching for unscheduled Pods, and no other component needed to change.

---

### Lab 2.13.12 — Break the controller manager

```bash
docker exec k8s-arch-control-plane mv /etc/kubernetes/manifests/kube-controller-manager.yaml /tmp/

# Wait ~20 seconds, then scale the Deployment
kubectl scale deployment web --replicas=6
kubectl get deployment web                   # READY stays 3/6...
kubectl get rs -l app=web                    # ReplicaSet still wants 3

# Delete a Pod. Nothing replaces it!
kubectl delete pod $(kubectl get pod -l app=web -o name | head -1)
kubectl get pods -l app=web                  # only 2 Pods now

# Restore
docker exec k8s-arch-control-plane mv /tmp/kube-controller-manager.yaml /etc/kubernetes/manifests/
sleep 30
kubectl get deployment web                   # converges to 6/6
```

**Lesson:** the API server accepted `scale` (the spec was stored in etcd), but nothing *acted* on it because no controller was running. As soon as controllers returned, they reconciled. **Desired state is stored durably; controllers make it real.**

---

### Lab 2.13.13 — Simulate a node failure

```bash
kubectl get pods -o wide -l app=web          # note which Pods are on k8s-arch-worker

# "Power off" a worker node
docker stop k8s-arch-worker

# Watch the node status change (takes ~40 seconds)
kubectl get nodes -w
```

- After ~40 seconds the node becomes `NotReady`
- Pods on that node stay listed as `Running` for a while (the default eviction wait is 5 minutes)
- After ~5 minutes, replacement Pods are created on the surviving worker

```bash
kubectl describe node k8s-arch-worker | grep -A5 -i taints
kubectl get pods -o wide -l app=web -w       # watch rescheduling after the eviction timeout
```

Bring it back:

```bash
docker start k8s-arch-worker
kubectl get nodes -w                         # returns to Ready
```

---

### Lab 2.13.14 — Cleanup

```bash
kubectl delete deployment web
kubectl delete pod unscheduled --ignore-not-found

# Keep the cluster for Chapter 3, or delete it:
kind delete cluster --name k8s-arch
```

---

## 2.14 Common Pitfalls and Troubleshooting

| Symptom | Likely cause | What to check |
|---|---|---|
| `kubectl` says connection refused | API server down or wrong kubeconfig/context | `kubectl config current-context`, `kubectl cluster-info`, API server Pod/container |
| Node `NotReady` | kubelet stopped, runtime down, no CNI, network partition | `systemctl status kubelet`, `journalctl -u kubelet`, `kubectl describe node` |
| Pods stuck `Pending`, no events | Scheduler not running | `kubectl get pods -n kube-system`, scheduler logs |
| Pods `Pending` with `FailedScheduling` | No node fits (resources, taints, affinity) | `kubectl describe pod` → events |
| Deployment changes not applied | Controller manager down | Check its Pod and leader lease |
| Cluster very slow / API timeouts | etcd disk latency, too many objects | etcd metrics; disk performance |
| Nodes join but Pods have no network | CNI not installed or crashed | `kubectl get pods -n kube-system`, CNI Pod logs |
| Certificates expired (kubeadm, after 1 year) | Cert rotation not performed | `kubeadm certs check-expiration` (Chapter 29) |
| Wrong cluster targeted | Multiple contexts | `kubectl config get-contexts` |

**Component log locations**

```bash
# Control plane (static Pods)
kubectl logs -n kube-system kube-apiserver-<node>
kubectl logs -n kube-system kube-scheduler-<node> --previous     # if it crashed

# Kubelet (systemd, on the node)
journalctl -u kubelet -f

# Runtime level (on the node)
crictl ps -a
crictl logs <container-id>
```

---

## 2.15 Exercises

### Exercise 1 — Concept check
1. Which component is the only one allowed to communicate directly with etcd?
2. What is the difference between the scheduler and the kubelet?
3. Why is running 4 etcd members no better than running 3?
4. What are the two phases of scheduling?
5. What is a static Pod and why does kubeadm use them for the control plane?
6. Which port does the API server use by default? And the kubelet?
7. If the scheduler is down, what breaks and what keeps working?

### Exercise 2 — Trace the request
You run `kubectl scale deployment web --replicas=5` on a Deployment that currently has 3 replicas. Write out, in order, every component involved and what each one does (from `kubectl` to the two new containers running).

### Exercise 3 — Map the cluster
On your kind cluster, produce a table listing every Pod in `kube-system`, its node, its purpose, and whether it is a Deployment, DaemonSet, or static Pod.

### Exercise 4 — Read the API
Using only `kubectl get --raw` (no `kubectl get pods`), list the names of all Pods in the `kube-system` namespace. *Hint: pipe to `jq` or use `-o` formatting if available.*

### Exercise 5 — Find the leader
Determine which control plane instance currently holds the leader lease for the scheduler and the controller manager. Then explain why, in a single-control-plane kind cluster, both are on the same node, and what would happen in a 3-node HA control plane.

### Exercise 6 — Watch API for a resource
Use `curl` through `kubectl proxy` to watch Pod events in the `default` namespace (`?watch=true`). In another terminal, create and delete a Pod, and note the `ADDED`, `MODIFIED`, and `DELETED` events you receive.

### Exercise 7 — Break something else
Predict, then test, what happens when you stop the **kubelet** on a worker node:
```bash
docker exec k8s-arch-worker systemctl stop kubelet
```
Which components notice, and how long does it take? What state do the Pods on that node show? Restore with `systemctl start kubelet`.

### Exercise 8 — Object anatomy
Create a Pod and examine its full YAML (`kubectl get pod <name> -o yaml`). Identify: `uid`, `resourceVersion`, `creationTimestamp`, `ownerReferences` (for a Pod made by a Deployment), `spec.nodeName`, `status.phase`, `status.podIP`, and `status.conditions`. Explain who wrote each of these fields (you, the API server, the scheduler, or the kubelet).

### Exercise 9 — Design question
A company runs a production cluster on 3 VMs in the same rack, with a single control plane node and 2 workers. List at least five risks and propose an improved architecture.

### Exercise 10 — Challenge: Prove the hub-and-spoke model
Using `kubectl get pods -n kube-system -o yaml` or the manifests in `/etc/kubernetes/manifests`, find the flags that tell (a) the scheduler and (b) the controller manager how to reach the API server. What file do they use for credentials? Why don't they need to know where etcd is?

---

## 2.16 Exercise Solutions

<details>
<summary><strong>Solution 1 — Concept check</strong></summary>

1. **kube-apiserver.**
2. The **scheduler** decides *which node* a Pod should run on. The **kubelet** runs on that node and actually *starts and manages* the Pod's containers.
3. Quorum for 4 is 3 (majority), so it still tolerates only 1 failure, the same as 3 members, while adding more overhead and an extra failure point.
4. **Filtering** (remove unsuitable nodes) and **scoring** (rank the rest).
5. A static Pod is defined by a manifest file on a node's disk and managed directly by the kubelet, with no API server or scheduler required. kubeadm uses them because the control plane must start before an API server exists.
6. API server: **6443**; kubelet: **10250**.
7. **Breaks:** new Pods stay `Pending` (nothing assigns nodes). **Keeps working:** already-running Pods, the API server, other controllers (scaling still creates Pod objects, but they stay unscheduled), Services for existing Pods.
</details>

<details>
<summary><strong>Solution 2 — Trace the request</strong></summary>

1. `kubectl` sends a PATCH/PUT to the scale subresource on the API server.
2. **API server** authenticates, authorizes (RBAC), runs admission, validates, and stores `spec.replicas=5` in **etcd**.
3. **Deployment controller** (in controller-manager) sees the change and updates the ReplicaSet's replicas to 5.
4. **ReplicaSet controller** sees `desired 5 != actual 3` and creates 2 new Pod objects (unscheduled).
5. **Scheduler** sees 2 unscheduled Pods, filters and scores nodes, and binds each Pod to a node.
6. **kubelet** on each chosen node sees a new Pod assigned to it, calls the **runtime via CRI** to pull the image and start containers, and the **CNI plugin** assigns the Pod IP.
7. kubelet reports Pod status `Running`; the **EndpointSlice controller** adds the new Pods to any matching Service; the ReplicaSet and Deployment status are updated to 5 ready.
</details>

<details>
<summary><strong>Solution 3 — Map the cluster (sample)</strong></summary>

| Pod | Purpose | Type |
|---|---|---|
| etcd-\<cp\> | Cluster datastore | Static Pod |
| kube-apiserver-\<cp\> | API | Static Pod |
| kube-scheduler-\<cp\> | Scheduling | Static Pod |
| kube-controller-manager-\<cp\> | Controllers | Static Pod |
| coredns-xxxxx (x2) | DNS | Deployment |
| kube-proxy-xxxxx (x3) | Service networking | DaemonSet |
| kindnet-xxxxx (x3) | CNI | DaemonSet |

Use `kubectl get pods -n kube-system -o wide` and `kubectl get pod <name> -o jsonpath='{.metadata.ownerReferences[0].kind}'` (static Pods show `Node` as owner).
</details>

<details>
<summary><strong>Solution 4 — Read the API</strong></summary>

```bash
kubectl get --raw /api/v1/namespaces/kube-system/pods | jq -r '.items[].metadata.name'
# Without jq:
kubectl get --raw /api/v1/namespaces/kube-system/pods | grep -o '"name":"[^"]*"' | head -20
```
</details>

<details>
<summary><strong>Solution 5 — Find the leader</strong></summary>

```bash
kubectl get lease kube-scheduler -n kube-system -o jsonpath='{.spec.holderIdentity}'; echo
kubectl get lease kube-controller-manager -n kube-system -o jsonpath='{.spec.holderIdentity}'; echo
```
The holder identity includes the node's hostname (plus a unique suffix). With one control plane node there's only one candidate, so it always wins. In a 3-node HA setup, all three run these components but only one instance of each is active. If the leader fails to renew its lease, another instance acquires the lease and takes over within seconds. (The scheduler leader and controller-manager leader may be on *different* nodes.)
</details>

<details>
<summary><strong>Solution 6 — Watch API</strong></summary>

```bash
kubectl proxy --port=8001 &
curl -sN "http://localhost:8001/api/v1/namespaces/default/pods?watch=true"
# In another terminal:
kubectl run watchme --image=nginx:1.27
kubectl delete pod watchme
```
Each line is a JSON event with `"type":"ADDED"`, several `"MODIFIED"` (as it gets scheduled, starts, gets an IP, becomes Ready), and finally `"DELETED"`. This is the exact mechanism controllers use via informers.
</details>

<details>
<summary><strong>Solution 7 — Stop the kubelet</strong></summary>

- The node stops updating its Lease and status.
- After ~40 seconds, the node controller marks the node `NotReady` (`Unknown`) and adds `unreachable` taints.
- Pods on the node still display `Running` (nobody has updated their status), until the ~5 minute toleration expires. Then they're marked for eviction and replacement Pods are created elsewhere by their ReplicaSets.
- Containers on the node may actually keep running (only the manager is stopped); this can cause "split-brain" concerns for stateful apps (see Chapter 12).
- `systemctl start kubelet` restores the node to `Ready`.
</details>

<details>
<summary><strong>Solution 8 — Object anatomy</strong></summary>

| Field | Written by |
|---|---|
| `metadata.name`, `spec.containers` | You (or a controller, for Pods created by a Deployment) |
| `uid`, `resourceVersion`, `creationTimestamp` | API server |
| `ownerReferences` | The controller that created the Pod (ReplicaSet controller) |
| `spec.nodeName` | Scheduler (binding) |
| `status.phase`, `status.conditions`, `status.podIP`, `containerStatuses` | Kubelet (with IP assigned via CNI) |
</details>

<details>
<summary><strong>Solution 9 — Design question (sample answer)</strong></summary>

**Risks:** single control plane node (no HA for management); single rack (power/network failure kills everything); no etcd redundancy or backups; only 2 workers (little spare capacity for failures/upgrades); no separation of failure domains; upgrade downtime for the control plane; no monitoring/alerting; possibly no load balancer for the API.

**Improved architecture:** 3 control plane nodes (stacked etcd) behind a load balancer, spread across at least 2–3 availability zones/racks; 3+ workers spread across zones; scheduled etcd snapshots stored off-cluster; monitoring on etcd, API server, and nodes; consider a managed service (EKS/GKE/AKS) to offload the control plane.
</details>

<details>
<summary><strong>Solution 10 — Prove hub-and-spoke</strong></summary>

```bash
docker exec k8s-arch-control-plane grep -E 'kubeconfig|master' \
  /etc/kubernetes/manifests/kube-scheduler.yaml \
  /etc/kubernetes/manifests/kube-controller-manager.yaml
```
You'll see `--kubeconfig=/etc/kubernetes/scheduler.conf` (and `controller-manager.conf`), files that hold the API server address and client credentials. Neither component has any etcd flags. They only know the API server, which is the only component that talks to etcd (`kube-apiserver.yaml` has `--etcd-servers`, `--etcd-cafile`, etc.).
</details>

---

## 2.17 Quick Reference Cheat Sheet

**Architecture at a glance**

| Component | Where | Role |
|---|---|---|
| kube-apiserver | Control plane | Front door; auth, validation, watch; only etcd client |
| etcd | Control plane | Consistent key-value store; source of truth |
| kube-scheduler | Control plane | Assigns unscheduled Pods to nodes |
| kube-controller-manager | Control plane | Runs reconciliation controllers |
| cloud-controller-manager | Control plane (cloud only) | Cloud integrations (LB, nodes, routes) |
| kubelet | Every node | Runs Pods via CRI, reports status, probes |
| kube-proxy | Every node | Programs Service routing rules |
| Container runtime | Every node | Actually runs containers (containerd, CRI-O) |
| CoreDNS | Add-on | Cluster DNS |
| CNI plugin | Add-on | Pod networking |

**Commands used in this chapter**

```bash
# Cluster inspection
kubectl cluster-info
kubectl get nodes -o wide
kubectl get pods -n kube-system -o wide
kubectl describe node <node>
kubectl get componentstatuses          # deprecated; prefer /readyz
kubectl get --raw /readyz?verbose
kubectl api-resources
kubectl api-versions
kubectl explain <resource>[.field]

# Debugging & verbosity
kubectl get <res> -v=6                 # log HTTP requests
kubectl get events --sort-by=.lastTimestamp
kubectl get events --watch
kubectl logs -n kube-system <pod>

# Node-level (inside a node)
systemctl status kubelet
journalctl -u kubelet -f
crictl ps / crictl images / crictl logs <id>
ls /etc/kubernetes/manifests
ls /etc/kubernetes/pki

# kind
kind create cluster --name <n> --config <file>
kind get clusters
kind delete cluster --name <n>
```

**Key numbers:** API server `6443` · etcd `2379/2380` · kubelet `10250` · NodePorts `30000–32767` · node grace period ~`40s` · default Pod eviction toleration `300s`

---

## 2.18 Chapter Summary

- A cluster has a **control plane** (API server, etcd, scheduler, controller manager, optional cloud controller manager) and **worker nodes** (kubelet, kube-proxy, container runtime).
- The **API server** is the hub: it authenticates, authorizes, validates, persists to **etcd**, and provides **watch**. All other components talk only to it.
- Kubernetes is a set of **independent control loops**: each watches objects, compares desired vs actual, and acts. No component commands another directly.
- The **scheduler** picks nodes; the **kubelet** runs Pods. Controllers create the objects that drive both.
- **CRI, CNI, and CSI** make runtimes, networking, and storage pluggable.
- **Add-ons** like CoreDNS and a CNI plugin run as normal workloads but are essential to a working cluster.
- Control planes are typically run as **static Pods** (kubeadm) and made **highly available** with 3+ nodes, a load balancer, quorum-based etcd, and leader election.
- Desired state survives component failures because it's stored in etcd; components catch up when they return.

---

## 2.19 Self-Assessment Quiz

**1.** What does the API server do *before* persisting an object to etcd? (List the stages in order.)

**2.** Which component watches for Pods with an empty `spec.nodeName`?
A) kubelet  B) kube-proxy  C) kube-scheduler  D) CoreDNS

**3.** How many failures can a 5-member etcd cluster tolerate?
A) 1  B) 2  C) 3  D) 4

**4.** True or false: The kubelet runs as a Pod on most clusters.

**5.** Which interface does the kubelet use to talk to containerd?
A) CNI  B) CSI  C) CRI  D) OCI

**6.** After a node stops sending heartbeats, roughly how long until its Pods are evicted by default?
A) 10 seconds  B) 40 seconds  C) ~5 minutes  D) 1 hour

**7.** What is the purpose of `resourceVersion`?

**8.** Why is CNI a hard requirement for a working node?

**9.** Which statement is true about the scheduler and controller manager in an HA control plane?
A) All instances are active at once  B) Only one instance is active, chosen by leader election  C) They don't need the API server  D) They store state in local files

**10.** You scale a Deployment from 3 to 6 but no new Pods appear, and existing Pods are fine. Which component is the most likely culprit?

<details>
<summary><strong>Answers</strong></summary>

1. Authentication → Authorization → Mutating admission → Schema validation → Validating admission → (then persist).
2. **C**.
3. **B** (quorum of 3; 2 can fail).
4. **False.** It is normally a host (systemd) service.
5. **C**.
6. **C** (~40s to detect + 300s toleration).
7. Optimistic concurrency control and a position marker for watches: updates based on stale versions are rejected.
8. Without a CNI plugin, Pod networking cannot be set up, so the node doesn't report `Ready` and Pods can't get IPs or communicate.
9. **B.**
10. **kube-controller-manager** (the Deployment/ReplicaSet controllers aren't reconciling).
</details>

---

## 2.20 Further Reading

- Kubernetes documentation — *Cluster Architecture*: <https://kubernetes.io/docs/concepts/architecture/>
- *Kubernetes Components*: <https://kubernetes.io/docs/concepts/overview/components/>
- *Controlling Access to the Kubernetes API*: <https://kubernetes.io/docs/concepts/security/controlling-access/>
- *Options for Highly Available Topology*: <https://kubernetes.io/docs/setup/production-environment/tools/kubeadm/ha-topology/>
- etcd documentation: <https://etcd.io/docs/>
- *Kubernetes the Hard Way* (Kelsey Hightower) — build a cluster by hand to see every component
- The Raft consensus visualization: <https://raft.github.io/>

---

## Cleanup Checklist (before Chapter 3)

- [ ] Scheduler and controller manager manifests restored (`ls /etc/kubernetes/manifests` shows all four files)
- [ ] All worker nodes `Ready` (`kubectl get nodes`)
- [ ] Test Deployments and Pods deleted
- [ ] Decide: keep the `k8s-arch` kind cluster, or delete it (`kind delete cluster --name k8s-arch`)

**Next up → Chapter 3: Setting Up a Local Environment**
