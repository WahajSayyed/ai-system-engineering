# Chapter 5: Pods

> **Part 2 — Core Workloads** | Estimated time: 6–8 hours | Level: Beginner → Intermediate

## What you will learn

By the end of this chapter you will be able to:

- Explain what a Pod is, why Kubernetes uses Pods instead of bare containers, and what containers in a Pod share
- Write complete Pod manifests (commands, args, environment variables, ports, resources)
- Describe the Pod lifecycle: phases, container states, conditions, startup, and termination
- Choose the right restart policy and understand `CrashLoopBackOff`
- Set resource **requests and limits** and predict scheduling, throttling, and `OOMKilled` behavior
- Configure **liveness, readiness, and startup probes** correctly
- Use **init containers**, **sidecars**, and other multi-container patterns
- Shut Pods down gracefully with `SIGTERM`, `preStop` hooks, and grace periods
- Apply basic Pod-level security settings
- Diagnose the most common Pod failures using `kubectl`

## Prerequisites

- Chapters 1–4 completed
- The `kind-dev` cluster running; `kubectl` and the `k` alias working
- Comfort with `kubectl apply`, `get`, `describe`, `logs`, `exec` (Chapter 4)

---

## 5.1 What Is a Pod?

A **Pod** is the smallest deployable unit in Kubernetes. It wraps **one or more containers** that are always scheduled together on the same node and share certain resources.

```
┌────────────────────────── Pod (one IP address) ──────────────────────────┐
│                                                                           │
│  ┌──────────────┐   ┌──────────────┐    Shared by all containers:         │
│  │ Container A  │   │ Container B  │     • Network namespace (IP, ports,  │
│  │  (app)       │   │  (sidecar)   │       localhost)                     │
│  └──────┬───────┘   └──────┬───────┘     • Volumes (if mounted)           │
│         │   localhost      │             • IPC and hostname (UTS)         │
│         └──────────────────┘             • (optionally) process namespace │
│                                                                           │
│  ┌────────────────────────────────────────────────────────────────────┐  │
│  │  Volumes: emptyDir, configMap, secret, PVC ...                     │  │
│  └────────────────────────────────────────────────────────────────────┘  │
└───────────────────────────────────────────────────────────────────────────┘
```

### 5.1.1 Why Pods and not just containers?

Some applications need tightly coupled helper processes: a web server and a log shipper, an app and a local proxy, a main process and a config reloader. A Pod lets these containers:

- Talk to each other over `localhost`
- Share files through volumes
- Be scheduled, started, scaled, and deleted **as one unit**

### 5.1.2 What containers in a Pod share, and don't share

| Shared | Not shared |
|---|---|
| Pod IP address and port space | Container filesystems (each has its own image root filesystem) |
| `localhost` communication | CPU/memory limits (each container has its own) |
| Mounted volumes (when both mount them) | Process IDs (by default; see `shareProcessNamespace`) |
| Hostname | Environment variables |
| IPC namespace | Restart cycles (each container restarts independently) |

> Because containers share a network namespace, **two containers in one Pod cannot listen on the same port.** (You'll see this fail in the lab.)

### 5.1.3 How it works: the "pause" container

Each Pod has a tiny hidden **pause** (infrastructure) container that holds the network namespace open. Your containers join that namespace. This is why a single container can crash and restart without changing the Pod's IP.

### 5.1.4 Key facts to memorize

1. **One main container per Pod is the norm.** Add more only when they must be tightly coupled.
2. **Pods are ephemeral.** They can be killed, evicted, or replaced at any time. A new Pod gets a **new IP and name**.
3. **Pods don't heal themselves across nodes.** A bare Pod that dies with its node is gone. Controllers (Deployments, StatefulSets, Jobs; Chapters 6 and 13) recreate Pods.
4. **Scale by adding Pods, not containers.** To run more copies, run more Pods.
5. **Most Pod spec fields are immutable.** You can change little (mainly container images, `activeDeadlineSeconds`, and some tolerations). To change anything else, delete and recreate (a Deployment does this for you).
6. You almost never create bare Pods in production. But you must understand them, because **every workload is made of Pods**.

---

## 5.2 A Complete Pod Manifest

```yaml
apiVersion: v1
kind: Pod
metadata:
  name: web
  namespace: default
  labels:
    app: web
    tier: frontend
  annotations:
    owner: "team-platform"
spec:
  restartPolicy: Always                  # Always | OnFailure | Never
  terminationGracePeriodSeconds: 30
  serviceAccountName: default

  initContainers:                        # run to completion, one after another, BEFORE app containers
    - name: prepare
      image: busybox:1.36
      command: ["sh", "-c", "echo preparing; sleep 2"]

  containers:
    - name: nginx
      image: nginx:1.27
      imagePullPolicy: IfNotPresent      # Always | IfNotPresent | Never
      ports:
        - name: http
          containerPort: 80
          protocol: TCP
      env:
        - name: APP_MODE
          value: "production"
        - name: POD_NAME
          valueFrom:
            fieldRef:
              fieldPath: metadata.name
      resources:
        requests:
          cpu: 100m
          memory: 64Mi
        limits:
          memory: 128Mi
      readinessProbe:
        httpGet: { path: /, port: http }
        periodSeconds: 5
      livenessProbe:
        httpGet: { path: /, port: http }
        initialDelaySeconds: 10
        periodSeconds: 10
      securityContext:
        allowPrivilegeEscalation: false
      volumeMounts:
        - name: cache
          mountPath: /var/cache/nginx

  volumes:
    - name: cache
      emptyDir: {}
```

### 5.2.1 Field guide

| Field | Purpose |
|---|---|
| `metadata.name` | Unique in the namespace; DNS-1123 name (lowercase alphanumerics, `-`, `.`; ≤253 chars) |
| `spec.containers[]` | The app containers (at least one required) |
| `spec.initContainers[]` | Setup containers that must succeed first |
| `image` | Container image; pin a tag or digest |
| `command` / `args` | Override the image's ENTRYPOINT / CMD |
| `ports[].containerPort` | Informational (documents ports; does **not** open or block anything) |
| `env`, `envFrom` | Environment variables (literal values, Downward API, ConfigMaps, Secrets) |
| `resources` | CPU/memory requests and limits |
| `*Probe` | Health checks |
| `volumeMounts` / `volumes` | Storage attached to containers |
| `restartPolicy` | What the kubelet does when containers exit |
| `terminationGracePeriodSeconds` | Time allowed for graceful shutdown |
| `serviceAccountName` | Identity used to call the Kubernetes API |
| `nodeSelector`, `affinity`, `tolerations` | Scheduling constraints (Chapter 14) |
| `securityContext` | Users, privileges, filesystem restrictions |

### 5.2.2 `command` and `args` versus Docker's ENTRYPOINT and CMD

| Dockerfile | Pod spec | Effect |
|---|---|---|
| `ENTRYPOINT` | `command` | Replaces the image's ENTRYPOINT |
| `CMD` | `args` | Replaces the image's CMD |

| You set... | Result |
|---|---|
| Nothing | Image's `ENTRYPOINT` + `CMD` |
| Only `args` | Image's `ENTRYPOINT` + your `args` |
| Only `command` | Your `command` only (image's `CMD` is **ignored**) |
| Both | Your `command` + your `args` |

```yaml
command: ["sh", "-c"]
args: ["echo Hello from $(HOSTNAME); sleep 3600"]
```

> `$(VAR)` is expanded **by Kubernetes** from the container's `env` before start. A plain `$VAR` inside `sh -c` is expanded by the shell at run time.

### 5.2.3 Environment variables and the Downward API

Besides fixed values, a Pod can expose its own metadata to its containers without calling the API:

```yaml
env:
  - name: POD_NAME
    valueFrom: { fieldRef: { fieldPath: metadata.name } }
  - name: POD_NAMESPACE
    valueFrom: { fieldRef: { fieldPath: metadata.namespace } }
  - name: POD_IP
    valueFrom: { fieldRef: { fieldPath: status.podIP } }
  - name: NODE_NAME
    valueFrom: { fieldRef: { fieldPath: spec.nodeName } }
  - name: CPU_LIMIT
    valueFrom: { resourceFieldRef: { containerName: app, resource: limits.cpu } }
  - name: MEM_LIMIT
    valueFrom: { resourceFieldRef: { containerName: app, resource: limits.memory } }
```

Environment variables from ConfigMaps and Secrets come in Chapter 9.

> **Note:** Environment variables are fixed when the container starts. Changing a ConfigMap later doesn't update them in a running container.

---

## 5.3 The Pod Lifecycle

### 5.3.1 Pod phases (`status.phase`)

| Phase | Meaning |
|---|---|
| **Pending** | Accepted by the API, but not all containers are running yet (waiting to be scheduled, pulling images, running init containers) |
| **Running** | Bound to a node and at least one container is running (or starting/restarting) |
| **Succeeded** | All containers terminated successfully (exit 0) and won't restart (typical for Jobs) |
| **Failed** | All containers terminated and at least one failed (non-zero exit or killed) |
| **Unknown** | Pod state can't be determined (usually node communication failure) |

The `STATUS` column of `kubectl get pods` shows richer, derived text (`ContainerCreating`, `CrashLoopBackOff`, `Init:0/1`, `Terminating`, `ImagePullBackOff`, …) that is **not** the same as the phase.

### 5.3.2 Container states

Each container is in one of:

| State | Details |
|---|---|
| **Waiting** | Not yet running; `reason` tells why: `ContainerCreating`, `ImagePullBackOff`, `ErrImagePull`, `CrashLoopBackOff`, `CreateContainerConfigError`, `PodInitializing` |
| **Running** | Executing since `startedAt` |
| **Terminated** | Finished; `exitCode`, `reason` (`Completed`, `Error`, `OOMKilled`), `startedAt`, `finishedAt` |

`lastState` remembers the previous termination, which is essential for crash debugging.

### 5.3.3 Pod conditions (`status.conditions`)

| Condition | True when... |
|---|---|
| `PodScheduled` | Assigned to a node |
| `Initialized` | All init containers succeeded |
| `ContainersReady` | All containers are ready |
| `Ready` | Pod is ready to receive traffic (it will be added to Service endpoints) |

### 5.3.4 Start-up sequence

```
 kubectl apply
      │
      ▼
 [API server stores Pod]  →  phase: Pending  (no node yet)
      │
      ▼
 [Scheduler picks a node]  →  condition PodScheduled = True
      │
      ▼
 [kubelet: pull images, create volumes, set up network (CNI)]   STATUS: ContainerCreating
      │
      ▼
 [init containers run one at a time, each must exit 0]          STATUS: Init:0/2, Init:1/2 ...
      │
      ▼
 [app containers start together]     → postStart hook runs
      │
      ▼
 [startupProbe passes] → [livenessProbe begins]
      │
      ▼
 [readinessProbe passes]  → condition Ready = True → Pod receives Service traffic
      │
      ▼
 phase: Running
```

### 5.3.5 Termination sequence (memorize this)

When a Pod is deleted (or evicted):

```
 1. API server sets deletionTimestamp. Pod shows STATUS: Terminating.
    The grace period countdown starts (default 30s).

 2. In parallel:
      a) Endpoints controller removes the Pod from Service endpoints
         (traffic should stop arriving, but this takes a moment to propagate).
      b) kubelet runs the preStop hook (if any), then sends SIGTERM to each
         container's main process (PID 1).

 3. Containers should finish in-flight work and exit.

 4. When the grace period expires, kubelet sends SIGKILL to anything still alive.

 5. The Pod object is removed from the API.
```

Important consequences:

- The grace period covers **preStop + SIGTERM handling combined**.
- Your app must handle `SIGTERM`. Exec-form entrypoints and correct PID 1 signal handling matter (Chapter 1).
- There's a **race**: traffic can still arrive briefly after SIGTERM because endpoint removal propagates through kube-proxy/ingress asynchronously. A short `preStop` sleep is a common mitigation.
- Exit code `143` = terminated by `SIGTERM` (128+15); `137` = killed by `SIGKILL` (128+9), often the result of exceeding the grace period or OOM.

### 5.3.6 Restart policy

`spec.restartPolicy` applies to **all containers** in the Pod:

| Value | Restart when... | Typical use |
|---|---|---|
| `Always` (default) | Container exits for any reason | Long-running services (Deployments require this) |
| `OnFailure` | Exit code ≠ 0 | Jobs |
| `Never` | Never | One-shot tasks, debugging |

- The **kubelet** restarts containers **in place on the same node** (the Pod isn't rescheduled).
- Restarts use **exponential back-off**: 10s, 20s, 40s … capped at **5 minutes**. The timer resets after the container runs 10 minutes without problems.
- While waiting for a restart, the Pod shows **`CrashLoopBackOff`**. This isn't an error *type*; it's a symptom meaning "the container keeps crashing; I'm waiting before retrying." The cause is in `kubectl logs --previous` and `kubectl describe`.

### 5.3.7 Common statuses and what they usually mean

| STATUS | Meaning | First checks |
|---|---|---|
| `Pending` (no node) | Not scheduled | `describe` → Events: insufficient resources, taints, selectors, unbound PVC |
| `ContainerCreating` | Pulling image, mounting volumes, setting up network | Events: image pull, volume mount errors, CNI |
| `ErrImagePull` / `ImagePullBackOff` | Can't pull image | Wrong name/tag, private registry credentials, network |
| `Init:N/M` | Init containers running | `logs <pod> -c <init>` |
| `Init:CrashLoopBackOff` | An init container keeps failing | `logs -c <init> --previous` |
| `CrashLoopBackOff` | App keeps exiting | `logs --previous`, exit code in `describe` |
| `CreateContainerConfigError` | Bad config (missing ConfigMap/Secret key) | Events |
| `OOMKilled` (reason) | Exceeded memory limit | Raise limit / fix leak |
| `Completed` | Exited 0, won't restart | Normal for Jobs |
| `Error` | Exited non-zero, won't restart (`restartPolicy: Never/OnFailure`) | `logs`, exit code |
| `Evicted` | Node ran low on resources | `describe` → reason |
| `Terminating` | Deletion in progress | Stuck? finalizers, or the node is down |

---

## 5.4 Images and Pull Behavior

```yaml
image: nginx:1.27                          # tag (mutable in principle)
image: nginx@sha256:3f1a...                # digest (immutable) — best for reproducibility
image: ghcr.io/org/app:v1.4.2
imagePullPolicy: IfNotPresent
```

| `imagePullPolicy` | Behavior | Default when... |
|---|---|---|
| `IfNotPresent` | Pull only if the node doesn't have the image | Tag is specified and isn't `latest` |
| `Always` | Check the registry every time the container starts | Tag is `latest` or absent |
| `Never` | Never pull; must already be on the node | (explicit only) |

**Private registries** need `imagePullSecrets` (Chapter 9/18):

```yaml
spec:
  imagePullSecrets:
    - name: regcred
```

---

## 5.5 Resource Requests and Limits

```yaml
resources:
  requests:            # what the scheduler RESERVES for you
    cpu: 250m
    memory: 128Mi
  limits:              # the hard ceiling enforced at run time
    cpu: 500m
    memory: 256Mi
```

### 5.5.1 Units

| Resource | Units | Examples |
|---|---|---|
| **CPU** | Cores; `m` = millicores | `1` = 1 core, `500m` = 0.5 core, `100m` = 0.1 core |
| **Memory** | Bytes; use binary suffixes | `128Mi` (mebibytes), `1Gi`; `128M` = decimal megabytes |
| **Ephemeral storage** | Bytes | `1Gi` |

> ⚠️ **Classic mistake:** `memory: 128m` means **0.128 bytes** (milli-bytes), not 128 MB. Use `Mi`.

### 5.5.2 How they are used

| | Requests | Limits |
|---|---|---|
| Used by | **Scheduler** (finds a node with enough unreserved capacity) and the kubelet (relative CPU shares) | **Kubelet/kernel** (cgroups) |
| CPU behavior | Guarantees a proportional share under contention | Exceeding the limit ⇒ **throttling** (CPU is *compressible*; the app slows down but isn't killed) |
| Memory behavior | Reserved for scheduling only | Exceeding the limit ⇒ **OOMKilled** (memory is *incompressible*; exit code 137) |

### 5.5.3 Consequences

- A Pod with **no requests** is treated as needing nothing, so it can be packed on overloaded nodes.
- If **requests exceed any node's free capacity**, the Pod stays `Pending` (`FailedScheduling: Insufficient cpu/memory`).
- **Requests ≠ actual usage.** A node can be "full" by requests while nearly idle.
- CPU limits can cause latency through throttling even when the node has spare CPU. Many teams set CPU *requests* but leave CPU *limits* unset; memory requests **and** limits are usually set (often equal).

### 5.5.4 Quality of Service (QoS) classes

Derived automatically; determines eviction order under node pressure:

| Class | Rule | Eviction priority |
|---|---|---|
| **Guaranteed** | Every container has CPU **and** memory requests **equal to** limits | Last to be evicted |
| **Burstable** | At least one request or limit set, but not Guaranteed | Middle |
| **BestEffort** | No requests or limits at all | First to be evicted |

Check with `kubectl get pod <name> -o jsonpath='{.status.qosClass}'`. (More in Chapter 16.)

---

## 5.6 Health Probes

Probes let the kubelet ask a container "are you OK?" There are three kinds, and they do **different things**.

| Probe | Question | On failure |
|---|---|---|
| **Startup** | "Have you finished starting?" | Container is **restarted**; other probes are disabled until startup succeeds |
| **Liveness** | "Are you stuck/broken and should be restarted?" | Container is **restarted** |
| **Readiness** | "Can you accept traffic right now?" | Pod is **removed from Service endpoints** (no restart) |

```
 Startup probe ──passes──► Liveness + Readiness probes begin
                              │                 │
                     fails ▼  │        fails ▼  │
                       restart container   stop sending traffic
                                           (keep running; re-add when it passes again)
```

### 5.6.1 Probe mechanisms

```yaml
# 1. HTTP GET: success = status code 200-399
httpGet:
  path: /healthz
  port: 8080
  httpHeaders:
    - { name: X-Probe, value: kubelet }

# 2. TCP: success = connection opens
tcpSocket:
  port: 5432

# 3. Exec: success = exit code 0
exec:
  command: ["sh", "-c", "pg_isready -U postgres"]

# 4. gRPC (requires the gRPC health checking protocol)
grpc:
  port: 9000
```

### 5.6.2 Tuning parameters

| Field | Default | Meaning |
|---|---|---|
| `initialDelaySeconds` | 0 | Wait before the first probe |
| `periodSeconds` | 10 | How often to probe |
| `timeoutSeconds` | 1 | Probe times out after this |
| `successThreshold` | 1 | Consecutive successes needed to be "healthy" (must be 1 for liveness/startup) |
| `failureThreshold` | 3 | Consecutive failures before acting |

**Startup budget** = `failureThreshold × periodSeconds`. Example: `failureThreshold: 30`, `periodSeconds: 10` ⇒ the app has up to 300 seconds to start.

### 5.6.3 A well-designed example

```yaml
startupProbe:                  # allow up to 5 minutes for slow start
  httpGet: { path: /healthz, port: 8080 }
  periodSeconds: 10
  failureThreshold: 30
livenessProbe:                 # cheap, internal-only check
  httpGet: { path: /healthz, port: 8080 }
  periodSeconds: 10
  timeoutSeconds: 2
  failureThreshold: 3
readinessProbe:                # can include dependencies, e.g., DB connection
  httpGet: { path: /ready, port: 8080 }
  periodSeconds: 5
  timeoutSeconds: 2
  failureThreshold: 3
```

### 5.6.4 Probe best practices and pitfalls

| Do | Don't |
|---|---|
| Keep **liveness** checks lightweight and dependent only on the process itself | Make liveness depend on a database or downstream service; a DB outage would restart *every* Pod and make things worse |
| Use **readiness** for "can I serve?" (including dependency checks if you want traffic shifted away) | Use aggressive liveness settings (short `timeoutSeconds`, `failureThreshold: 1`) on slow-starting apps |
| Use a **startup probe** for slow starters instead of a huge `initialDelaySeconds` | Use the same expensive endpoint for all three |
| Make health endpoints fast and unauthenticated (or allow the kubelet) | Forget that probes count against your app's CPU/concurrency |
| Test that the probe fails when it should | Assume "no probe" = healthy forever: without readiness, traffic goes to a Pod as soon as containers start |

> Without a readiness probe, a container is considered ready the moment it starts. That's often too early and causes errors during rollouts.

---

## 5.7 Init Containers

**Init containers** run **before** the app containers, **one at a time, in order**, and each must **exit 0** before the next starts. If one fails, the kubelet retries it (per `restartPolicy`) and the app containers **don't start**.

```yaml
spec:
  initContainers:
    - name: wait-for-db
      image: busybox:1.36
      command: ["sh", "-c", "until nc -z db 5432; do echo waiting for db; sleep 2; done"]
    - name: migrate
      image: myapp:1.0
      command: ["./manage", "migrate"]
  containers:
    - name: app
      image: myapp:1.0
```

**Common uses**

- Wait for a dependency (database, another Service)
- Run database migrations
- Fetch/generate configuration or assets into a shared volume
- Set file permissions on volumes (`chown`)
- Register the Pod with an external system

**Differences from app containers**

| Init container | App container |
|---|---|
| Runs to completion, then exits | Runs for the life of the Pod |
| Sequential | Concurrent |
| No readiness/liveness probes (classic form) | Probes supported |
| Can use different images/tools (keeps tools out of the app image) | |

**Resources:** the Pod's effective request is `max( largest init request, sum of app container requests )`, because init containers run at different times.

### 5.7.1 Native sidecar containers

An init container with `restartPolicy: Always` becomes a **native sidecar**: it starts before the app containers, keeps running for the whole Pod lifetime, supports probes, and is shut down after the main containers (available in recent Kubernetes versions; generally available since 1.33).

```yaml
spec:
  initContainers:
    - name: log-shipper
      image: busybox:1.36
      restartPolicy: Always            # ← makes this a sidecar
      command: ["sh", "-c", "tail -F /logs/app.log"]
      volumeMounts: [{ name: logs, mountPath: /logs }]
  containers:
    - name: app
      image: busybox:1.36
      command: ["sh", "-c", "while true; do date >> /logs/app.log; sleep 2; done"]
      volumeMounts: [{ name: logs, mountPath: /logs }]
  volumes:
    - name: logs
      emptyDir: {}
```

This fixes an old problem: Jobs with regular sidecars never completed because the sidecar kept running. Native sidecars are terminated once the main containers finish.

---

## 5.8 Multi-Container Pod Patterns

| Pattern | Idea | Example |
|---|---|---|
| **Sidecar** | Helper that extends the main container | Log shipper, service-mesh proxy, config reloader, cert refresher |
| **Ambassador** | Proxy to the outside world, simplifying the main container's view | Local proxy that connects to a sharded database or handles auth |
| **Adapter** | Normalize or transform output | Convert app metrics/logs into a standard format for monitoring |
| **Init** (before main) | Prepare the environment | See 5.7 |

```
 Sidecar:                 Ambassador:                 Adapter:
 ┌──────────────┐         ┌──────────────┐            ┌──────────────┐
 │ app ──►file──┼─►ship   │ app ─localhost─► proxy ──►│ app ─►metrics├─► adapter ─► standard
 └──────────────┘         └──────────────┘   external └──────────────┘   format
```

**Communication methods inside a Pod:** `localhost:<port>`, shared volumes, shared process namespace (if enabled), and signals (with shared PID namespace).

**When *not* to use multi-container Pods:** if two components scale independently, have different lifecycles, or don't need `localhost`/shared-disk coupling, they belong in **separate Pods** (for example, the web server and database).

---

## 5.9 Lifecycle Hooks and Graceful Shutdown

### 5.9.1 Hooks

```yaml
lifecycle:
  postStart:                        # runs right after the container is created (concurrently with ENTRYPOINT)
    exec:
      command: ["sh", "-c", "echo started > /tmp/started"]
  preStop:                          # runs BEFORE SIGTERM is sent
    exec:
      command: ["sh", "-c", "sleep 5"]
```

Hook handlers: `exec` and `httpGet` (and, in newer versions, a built-in `sleep` action). If a hook fails, the container is killed.

### 5.9.2 Graceful shutdown recipe

1. Make your app **handle `SIGTERM`**: stop accepting new work, finish in-flight requests, close connections, then exit 0.
2. Run your app as **PID 1 in exec form** (or use a tiny init like `tini`) so signals arrive.
3. Add a short **`preStop` sleep** (for example, 5 seconds) so load balancers and kube-proxy stop routing new traffic before shutdown begins.
4. Set `terminationGracePeriodSeconds` to **longer than** `preStop` + your longest request/drain time.

```yaml
spec:
  terminationGracePeriodSeconds: 45
  containers:
    - name: app
      image: myapp:1.0
      lifecycle:
        preStop:
          exec: { command: ["sh", "-c", "sleep 8"] }
```

---

## 5.10 Pod Security Basics

A minimal hardening baseline (full coverage in Chapter 18):

```yaml
spec:
  securityContext:                    # Pod-level
    runAsNonRoot: true
    runAsUser: 10001
    runAsGroup: 10001
    fsGroup: 10001                    # group ownership applied to mounted volumes
    seccompProfile: { type: RuntimeDefault }
  containers:
    - name: app
      image: myapp:1.0
      securityContext:                # container-level
        allowPrivilegeEscalation: false
        readOnlyRootFilesystem: true
        capabilities:
          drop: ["ALL"]
      volumeMounts:
        - { name: tmp, mountPath: /tmp }     # writable scratch space
  volumes:
    - name: tmp
      emptyDir: {}
```

**Notes**

- `readOnlyRootFilesystem: true` requires you to provide writable `emptyDir` volumes for temp/cache directories.
- Images that expect to be root (many stock images, such as the official `nginx`) may fail with `runAsNonRoot`. Use unprivileged variants (for example `nginxinc/nginx-unprivileged`) or fix the image.
- Avoid `privileged: true`, `hostNetwork`, `hostPID`, and `hostPath` unless you truly need them (system agents).

---

## 5.11 Pod Networking Basics

- Every Pod gets **one IP address** (from the CNI plugin) that other Pods can reach directly, without NAT.
- Containers within a Pod use **`localhost`**.
- Pod IPs are **ephemeral**; use a **Service** (Chapter 7) for a stable address.
- `containerPort` is documentation; the container must actually listen (on `0.0.0.0`, not just `127.0.0.1`, if others must reach it).
- **DNS:** by default (`dnsPolicy: ClusterFirst`) Pods resolve cluster Service names via CoreDNS and inherit search domains, so `db` resolves to `db.<namespace>.svc.cluster.local`.
- `hostNetwork: true` puts the Pod in the node's network namespace (for agents; risks port conflicts). `hostPort` binds a node port; both limit scheduling and are generally avoided.

---

## 5.12 Debugging Pods: the Full Toolkit

```bash
# 1. What state? Where? Which IP?
kubectl get pod web -o wide
kubectl get pod web -o yaml | less
kubectl get pod web -o jsonpath='{.status.phase}{"\n"}{.status.qosClass}{"\n"}'

# 2. Why? (Events are at the bottom)
kubectl describe pod web

# 3. What did the app say?
kubectl logs web
kubectl logs web -c <container>
kubectl logs web --previous                 # the crashed instance
kubectl logs web --all-containers --timestamps

# 4. Look inside
kubectl exec -it web -- sh
kubectl exec web -c <container> -- env

# 5. Extract exit codes and reasons
kubectl get pod web -o jsonpath='{.status.containerStatuses[0].lastState.terminated}'
kubectl get pod web -o jsonpath='{.status.containerStatuses[0].lastState.terminated.exitCode}{"\n"}'
kubectl get pod web -o jsonpath='{.status.containerStatuses[0].restartCount}{"\n"}'

# 6. No shell or tools in the image? Attach an ephemeral debug container
kubectl debug -it web --image=busybox:1.36 --target=nginx

# 7. Make a debuggable copy of a crashing Pod
kubectl debug web -it --copy-to=web-debug --container=nginx -- sh

# 8. Reach it from your laptop
kubectl port-forward pod/web 8080:80
```

**Decision flow**

```
Pod not Running?
├─ Pending, no node ───────────► describe → Events (resources? taints? selector? PVC?)
├─ ContainerCreating (stuck) ──► describe → Events (image pull? volume? CNI?)
├─ ImagePullBackOff ───────────► image name/tag/credentials/network
├─ Init:… ─────────────────────► logs -c <init-container> [--previous]
├─ CrashLoopBackOff ───────────► logs --previous; exit code (1 app error, 137 OOM/kill, 139 segfault, 143 SIGTERM)
├─ Running but 0/1 Ready ──────► readiness probe failing: describe → "Readiness probe failed"
└─ Running & Ready but broken ─► logs, exec, port-forward, check Service selector/endpoints
```

---

## 5.13 Hands-On Lab

> Uses the `kind-dev` cluster. Start clean:

```bash
mkdir -p ~/k8s-course/ch05 && cd ~/k8s-course/ch05
kubectl create namespace ch05
kubectl config set-context --current --namespace=ch05
kubectl config current-context            # kind-dev
```

### Lab 5.13.1 — Your first Pods (imperative and declarative)

```bash
# Imperative
kubectl run hello --image=nginx:1.27 --port=80 --labels="app=hello"
kubectl get pod hello -o wide
kubectl get pod hello -w                    # watch Pending → ContainerCreating → Running (Ctrl+C)
```

**`pod-basic.yaml`**

```yaml
apiVersion: v1
kind: Pod
metadata:
  name: basic
  labels:
    app: basic
spec:
  containers:
    - name: web
      image: nginx:1.27
      ports:
        - containerPort: 80
```

```bash
kubectl apply -f pod-basic.yaml
kubectl get pods -o wide                     # note IPs and nodes
kubectl describe pod basic | sed -n '1,25p;/Events/,$p'
kubectl get pod basic -o jsonpath='{.status.podIP}{"  "}{.spec.nodeName}{"  "}{.status.phase}{"\n"}'

# Reach it
kubectl port-forward pod/basic 8080:80 &
sleep 2 && curl -sI localhost:8080 | head -1
kill %1

# Pod IPs are reachable from other Pods (not from your laptop)
IP=$(kubectl get pod basic -o jsonpath='{.status.podIP}')
kubectl run curl --rm -it --restart=Never --image=curlimages/curl -- curl -sI http://$IP
```

**Pods are not self-healing across deletion:**

```bash
kubectl delete pod hello
kubectl get pods                             # it's gone for good: no controller owns it
```

### Lab 5.13.2 — `command`, `args`, and environment variables

**`pod-cmd.yaml`**

```yaml
apiVersion: v1
kind: Pod
metadata:
  name: cmd-demo
spec:
  restartPolicy: Never
  containers:
    - name: app
      image: busybox:1.36
      env:
        - name: GREETING
          value: "Hello"
        - name: POD_NAME
          valueFrom: { fieldRef: { fieldPath: metadata.name } }
        - name: POD_IP
          valueFrom: { fieldRef: { fieldPath: status.podIP } }
        - name: NODE_NAME
          valueFrom: { fieldRef: { fieldPath: spec.nodeName } }
        - name: MEM_LIMIT
          valueFrom: { resourceFieldRef: { containerName: app, resource: limits.memory } }
      command: ["sh", "-c"]
      args:
        - echo "$(GREETING) from $POD_NAME ($POD_IP) on $NODE_NAME, mem limit=$MEM_LIMIT bytes"
      resources:
        limits:
          memory: 64Mi
```

```bash
kubectl apply -f pod-cmd.yaml
kubectl wait --for=jsonpath='{.status.phase}'=Succeeded pod/cmd-demo --timeout=60s
kubectl logs cmd-demo
kubectl get pod cmd-demo                     # STATUS: Completed (phase Succeeded)
```

Note the two kinds of expansion: `$(GREETING)` is replaced by Kubernetes; `$POD_NAME` is expanded by the shell.

### Lab 5.13.3 — Watch the lifecycle with an init container

**`pod-init.yaml`**

```yaml
apiVersion: v1
kind: Pod
metadata:
  name: init-demo
spec:
  initContainers:
    - name: step-1
      image: busybox:1.36
      command: ["sh", "-c", "echo step 1; sleep 8"]
    - name: step-2-generate
      image: busybox:1.36
      command: ["sh", "-c", "echo '<h1>Generated by an init container</h1>' > /work/index.html; sleep 5"]
      volumeMounts:
        - { name: html, mountPath: /work }
  containers:
    - name: web
      image: nginx:1.27
      volumeMounts:
        - { name: html, mountPath: /usr/share/nginx/html }
  volumes:
    - name: html
      emptyDir: {}
```

```bash
kubectl apply -f pod-init.yaml && kubectl get pod init-demo -w
# You'll see: Init:0/2 → Init:1/2 → PodInitializing → Running   (Ctrl+C)

kubectl logs init-demo -c step-1
kubectl get pod init-demo -o jsonpath='{range .status.conditions[*]}{.type}={.status}{"\n"}{end}'
kubectl exec init-demo -- cat /usr/share/nginx/html/index.html
```

**A failing init container blocks the Pod:**

```bash
cat > pod-bad-init.yaml <<'EOF'
apiVersion: v1
kind: Pod
metadata:
  name: bad-init
spec:
  initContainers:
    - name: fail
      image: busybox:1.36
      command: ["sh", "-c", "echo failing; exit 1"]
  containers:
    - name: web
      image: nginx:1.27
EOF
kubectl apply -f pod-bad-init.yaml
kubectl get pod bad-init -w                  # Init:Error → Init:CrashLoopBackOff (Ctrl+C)
kubectl logs bad-init -c fail
kubectl describe pod bad-init | tail -10
kubectl delete pod bad-init
```

### Lab 5.13.4 — Init container that waits for a dependency

```bash
cat > pod-wait.yaml <<'EOF'
apiVersion: v1
kind: Pod
metadata:
  name: needs-backend
spec:
  initContainers:
    - name: wait-for-backend
      image: busybox:1.36
      command: ["sh", "-c", "until wget -q -O /dev/null http://backend; do echo waiting for backend...; sleep 2; done; echo backend is up"]
  containers:
    - name: app
      image: nginx:1.27
EOF

kubectl apply -f pod-wait.yaml
kubectl get pod needs-backend               # Init:0/1
kubectl logs needs-backend -c wait-for-backend --tail=3

# Now provide the dependency
kubectl create deployment backend --image=nginx:1.27
kubectl expose deployment backend --port=80

kubectl get pod needs-backend -w             # progresses to Running (Ctrl+C)
kubectl logs needs-backend -c wait-for-backend | tail -2

kubectl delete pod needs-backend
kubectl delete deployment,service backend
```

### Lab 5.13.5 — Restart policies

```bash
cat > pod-restart.yaml <<'EOF'
apiVersion: v1
kind: Pod
metadata: { name: rp-always }
spec:
  restartPolicy: Always
  containers:
    - { name: c, image: busybox:1.36, command: ["sh","-c","echo run; sleep 5; exit 0"] }
---
apiVersion: v1
kind: Pod
metadata: { name: rp-onfailure-fail }
spec:
  restartPolicy: OnFailure
  containers:
    - { name: c, image: busybox:1.36, command: ["sh","-c","echo run; sleep 5; exit 1"] }
---
apiVersion: v1
kind: Pod
metadata: { name: rp-onfailure-ok }
spec:
  restartPolicy: OnFailure
  containers:
    - { name: c, image: busybox:1.36, command: ["sh","-c","echo run; sleep 5; exit 0"] }
---
apiVersion: v1
kind: Pod
metadata: { name: rp-never }
spec:
  restartPolicy: Never
  containers:
    - { name: c, image: busybox:1.36, command: ["sh","-c","echo run; sleep 5; exit 1"] }
EOF

kubectl apply -f pod-restart.yaml
sleep 45
kubectl get pods
```

Predict before looking: which Pods restart, and which show `Completed`, `Error`, or `CrashLoopBackOff`? Verify with `kubectl get pod <name> -o jsonpath='{.status.containerStatuses[0].restartCount}'`.

Expected: `rp-always` restarts even on exit 0 (shows `Completed`/`CrashLoopBackOff` cycles); `rp-onfailure-fail` restarts (exit 1); `rp-onfailure-ok` ends `Completed`; `rp-never` ends `Error`.

**Observe the back-off growth:**

```bash
kubectl get pod rp-always -w                 # watch restart intervals stretch (Ctrl+C after a few minutes)
kubectl describe pod rp-always | grep -E "Restart Count|Back-off|Last State" -A2
kubectl delete -f pod-restart.yaml
```

### Lab 5.13.6 — Diagnose a crash loop

```bash
kubectl run crash --image=busybox:1.36 --restart=Always -- sh -c 'echo "booting..."; echo "fatal: config missing" >&2; exit 3'
kubectl get pod crash -w                    # Error → CrashLoopBackOff (Ctrl+C)

kubectl logs crash                          # current attempt (may be empty between restarts)
kubectl logs crash --previous
kubectl get pod crash -o jsonpath='{.status.containerStatuses[0].lastState.terminated.exitCode}{"\n"}'   # 3
kubectl describe pod crash | grep -A8 "Last State"
kubectl delete pod crash
```

### Lab 5.13.7 — Resources, QoS, OOMKilled, and unschedulable Pods

**QoS classes**

```bash
cat > pod-qos.yaml <<'EOF'
apiVersion: v1
kind: Pod
metadata: { name: qos-guaranteed }
spec:
  containers:
    - name: c
      image: nginx:1.27
      resources:
        requests: { cpu: 100m, memory: 64Mi }
        limits:   { cpu: 100m, memory: 64Mi }
---
apiVersion: v1
kind: Pod
metadata: { name: qos-burstable }
spec:
  containers:
    - name: c
      image: nginx:1.27
      resources:
        requests: { cpu: 50m, memory: 32Mi }
        limits:   { memory: 128Mi }
---
apiVersion: v1
kind: Pod
metadata: { name: qos-besteffort }
spec:
  containers:
    - { name: c, image: nginx:1.27 }
EOF
kubectl apply -f pod-qos.yaml
sleep 10
for p in qos-guaranteed qos-burstable qos-besteffort; do
  echo "$p: $(kubectl get pod $p -o jsonpath='{.status.qosClass}')"
done
kubectl delete -f pod-qos.yaml
```

**OOMKilled**

```bash
cat > pod-oom.yaml <<'EOF'
apiVersion: v1
kind: Pod
metadata: { name: oom }
spec:
  restartPolicy: Never
  containers:
    - name: hog
      image: python:3.12-slim
      command: ["python", "-c", "x = b'x' * (200 * 1024 * 1024); print('allocated'); import time; time.sleep(60)"]
      resources:
        limits: { memory: 64Mi }
EOF
kubectl apply -f pod-oom.yaml
kubectl get pod oom -w                      # OOMKilled / Error (Ctrl+C)
kubectl get pod oom -o jsonpath='{.status.containerStatuses[0].state.terminated.reason}{"  exit="}{.status.containerStatuses[0].state.terminated.exitCode}{"\n"}'
# Expected: OOMKilled  exit=137
kubectl delete pod oom
```

Now raise the limit to `512Mi` and confirm it prints `allocated`.

**Unschedulable (request too large)**

```bash
kubectl run huge --image=nginx:1.27 --overrides='{"spec":{"containers":[{"name":"huge","image":"nginx:1.27","resources":{"requests":{"cpu":"64","memory":"512Gi"}}}]}}'
kubectl get pod huge                        # Pending
kubectl describe pod huge | tail -5         # FailedScheduling: Insufficient cpu / memory
kubectl get nodes -o custom-columns=NAME:.metadata.name,CPU:.status.allocatable.cpu,MEM:.status.allocatable.memory
kubectl delete pod huge
```

### Lab 5.13.8 — Readiness probe: traffic control

```bash
cat > pod-ready.yaml <<'EOF'
apiVersion: v1
kind: Pod
metadata:
  name: ready-demo
  labels: { app: ready-demo }
spec:
  containers:
    - name: app
      image: nginx:1.27
      readinessProbe:
        exec:
          command: ["cat", "/tmp/ready"]
        periodSeconds: 3
---
apiVersion: v1
kind: Service
metadata:
  name: ready-demo
spec:
  selector: { app: ready-demo }
  ports: [{ port: 80 }]
EOF
kubectl apply -f pod-ready.yaml

kubectl get pod ready-demo                   # Running but READY 0/1
kubectl describe pod ready-demo | grep -i "readiness"        # probe failing
kubectl get endpointslice -l kubernetes.io/service-name=ready-demo   # ENDPOINTS: <unset> — no traffic

kubectl exec ready-demo -- touch /tmp/ready
sleep 5
kubectl get pod ready-demo                   # READY 1/1
kubectl get endpointslice -l kubernetes.io/service-name=ready-demo   # Pod IP appears

kubectl exec ready-demo -- rm /tmp/ready
sleep 5
kubectl get pod ready-demo                   # READY 0/1 again — NOT restarted
kubectl get pod ready-demo -o jsonpath='{.status.containerStatuses[0].restartCount}{"\n"}'   # 0
kubectl delete -f pod-ready.yaml
```

**Key lesson:** failing readiness removes the Pod from the Service but **doesn't restart it**.

**HTTP readiness with a wrong path:**

```bash
kubectl run http-bad --image=nginx:1.27 --overrides='{"spec":{"containers":[{"name":"http-bad","image":"nginx:1.27","readinessProbe":{"httpGet":{"path":"/nope","port":80},"periodSeconds":3}}]}}'
sleep 12
kubectl get pod http-bad                     # never Ready
kubectl describe pod http-bad | grep -i "probe failed"       # HTTP probe failed with statuscode: 404
kubectl delete pod http-bad
```

### Lab 5.13.9 — Liveness probe: automatic restarts

```bash
cat > pod-live.yaml <<'EOF'
apiVersion: v1
kind: Pod
metadata: { name: live-demo }
spec:
  containers:
    - name: app
      image: busybox:1.36
      args: ["/bin/sh", "-c", "touch /tmp/healthy; sleep 30; rm -f /tmp/healthy; sleep 600"]
      livenessProbe:
        exec:
          command: ["cat", "/tmp/healthy"]
        initialDelaySeconds: 5
        periodSeconds: 5
EOF
kubectl apply -f pod-live.yaml
kubectl get pod live-demo -w                 # after ~45s RESTARTS becomes 1 (Ctrl+C)
kubectl describe pod live-demo | grep -E "Liveness|Killing|Unhealthy" 
kubectl get events --field-selector involvedObject.name=live-demo --sort-by=.lastTimestamp | tail -6
kubectl delete pod live-demo
```

### Lab 5.13.10 — Startup probe: protecting slow starters

Two Pods take 20 seconds to "start" and have an aggressive liveness probe. Only one has a startup probe.

```bash
cat > pod-startup.yaml <<'EOF'
apiVersion: v1
kind: Pod
metadata: { name: no-startup-probe }
spec:
  containers:
    - name: app
      image: busybox:1.36
      args: ["/bin/sh", "-c", "sleep 20; touch /tmp/started; sleep 3600"]
      livenessProbe:
        exec: { command: ["cat", "/tmp/started"] }
        periodSeconds: 3
        failureThreshold: 2
---
apiVersion: v1
kind: Pod
metadata: { name: with-startup-probe }
spec:
  containers:
    - name: app
      image: busybox:1.36
      args: ["/bin/sh", "-c", "sleep 20; touch /tmp/started; sleep 3600"]
      startupProbe:
        exec: { command: ["cat", "/tmp/started"] }
        periodSeconds: 2
        failureThreshold: 30              # up to 60 seconds to start
      livenessProbe:
        exec: { command: ["cat", "/tmp/started"] }
        periodSeconds: 3
        failureThreshold: 2
EOF
kubectl apply -f pod-startup.yaml
sleep 50
kubectl get pods no-startup-probe with-startup-probe
```

`no-startup-probe` is killed repeatedly (restarts climb; it never gets 20 seconds); `with-startup-probe` starts once and stays up.

```bash
kubectl delete -f pod-startup.yaml
```

### Lab 5.13.11 — Sidecar pattern with a shared volume

**`pod-sidecar.yaml`**

```yaml
apiVersion: v1
kind: Pod
metadata:
  name: sidecar-demo
spec:
  containers:
    - name: app
      image: busybox:1.36
      command: ["sh", "-c", "i=0; while true; do echo \"$(date +%T) request $i\" >> /logs/app.log; i=$((i+1)); sleep 2; done"]
      volumeMounts:
        - { name: logs, mountPath: /logs }
    - name: log-shipper
      image: busybox:1.36
      command: ["sh", "-c", "tail -F /logs/app.log"]
      volumeMounts:
        - { name: logs, mountPath: /logs, readOnly: true }
  volumes:
    - name: logs
      emptyDir: {}
```

```bash
kubectl apply -f pod-sidecar.yaml
kubectl get pod sidecar-demo                 # READY 2/2
kubectl logs sidecar-demo -c log-shipper --tail=5
kubectl logs sidecar-demo -c app             # app writes to a file, not stdout, so nothing here
kubectl exec sidecar-demo -c app -- tail -3 /logs/app.log
kubectl delete pod sidecar-demo
```

**Optional:** convert `log-shipper` into a **native sidecar** (move it under `initContainers` and add `restartPolicy: Always`), then observe the READY column and the start order.

### Lab 5.13.12 — Containers share localhost (and fight over ports)

```bash
cat > pod-localhost.yaml <<'EOF'
apiVersion: v1
kind: Pod
metadata: { name: local-demo }
spec:
  containers:
    - name: web
      image: nginx:1.27
    - name: poller
      image: curlimages/curl
      command: ["sh", "-c", "while true; do curl -s -o /dev/null -w '%{http_code}\\n' http://localhost:80; sleep 5; done"]
EOF
kubectl apply -f pod-localhost.yaml
sleep 15
kubectl logs local-demo -c poller --tail=3   # 200 — reached web via localhost
kubectl delete -f pod-localhost.yaml
```

Now break it with a port conflict:

```bash
cat > pod-conflict.yaml <<'EOF'
apiVersion: v1
kind: Pod
metadata: { name: conflict }
spec:
  containers:
    - { name: web1, image: nginx:1.27 }
    - { name: web2, image: nginx:1.27 }
EOF
kubectl apply -f pod-conflict.yaml
sleep 20
kubectl get pod conflict                     # 1/2 Ready, CrashLoopBackOff / Error
kubectl logs conflict -c web2 --tail=3       # bind() to 0.0.0.0:80 failed (98: Address in use)
kubectl delete -f pod-conflict.yaml
```

### Lab 5.13.13 — Graceful termination and PID 1

```bash
cat > pod-term.yaml <<'EOF'
apiVersion: v1
kind: Pod
metadata: { name: term-good }
spec:
  terminationGracePeriodSeconds: 15
  containers:
    - name: app
      image: busybox:1.36
      command: ["sh", "-c", "trap 'echo got SIGTERM, cleaning up; sleep 1; exit 0' TERM; echo started; while true; do sleep 1; done"]
---
apiVersion: v1
kind: Pod
metadata: { name: term-bad }
spec:
  terminationGracePeriodSeconds: 15
  containers:
    - name: app
      image: busybox:1.36
      command: ["sleep", "3600"]          # PID 1 ignores SIGTERM (no handler)
EOF
kubectl apply -f pod-term.yaml
sleep 10

time kubectl delete pod term-good           # ~2 seconds
time kubectl delete pod term-bad            # ~15 seconds: waited out the full grace period, then SIGKILL
```

For `term-good`, you can watch the message with `kubectl logs -f term-good` in another terminal *before* deleting. Explain the difference: PID 1 has no default signal handlers in Linux, so `sleep` as PID 1 ignores `SIGTERM`; the shell's `trap` handled it.

**preStop hook:**

```bash
kubectl run prestop --image=nginx:1.27 --overrides='{"spec":{"terminationGracePeriodSeconds":30,"containers":[{"name":"prestop","image":"nginx:1.27","lifecycle":{"preStop":{"exec":{"command":["sh","-c","echo preStop running > /proc/1/fd/1; sleep 6"]}}}}]}}'
kubectl wait --for=condition=Ready pod/prestop --timeout=60s
time kubectl delete pod prestop             # at least ~6 seconds due to the hook
```

### Lab 5.13.14 — Security context

```bash
cat > pod-sec.yaml <<'EOF'
apiVersion: v1
kind: Pod
metadata: { name: sec-demo }
spec:
  securityContext:
    runAsNonRoot: true
    runAsUser: 10001
    runAsGroup: 10001
    fsGroup: 10001
  containers:
    - name: app
      image: busybox:1.36
      command: ["sleep", "3600"]
      securityContext:
        allowPrivilegeEscalation: false
        readOnlyRootFilesystem: true
        capabilities: { drop: ["ALL"] }
      volumeMounts:
        - { name: tmp, mountPath: /tmp }
  volumes:
    - name: tmp
      emptyDir: {}
EOF
kubectl apply -f pod-sec.yaml
kubectl wait --for=condition=Ready pod/sec-demo --timeout=60s
kubectl exec sec-demo -- id                                  # uid=10001 gid=10001
kubectl exec sec-demo -- touch /etc/hacked                   # fails: read-only file system
kubectl exec sec-demo -- touch /tmp/ok && echo "/tmp is writable"
kubectl delete pod sec-demo
```

Now see how `runAsNonRoot` interacts with an image that wants root:

```bash
kubectl run nginx-nonroot --image=nginx:1.27 --overrides='{"spec":{"securityContext":{"runAsNonRoot":true},"containers":[{"name":"nginx-nonroot","image":"nginx:1.27"}]}}'
kubectl get pod nginx-nonroot                # CreateContainerConfigError
kubectl describe pod nginx-nonroot | tail -5 # image will run as root / must run as non-root
kubectl delete pod nginx-nonroot
```

### Lab 5.13.15 — Immutability and what you *can* change

```bash
kubectl apply -f pod-basic.yaml
kubectl set image pod/basic web=nginx:1.27.1         # allowed: image is mutable
kubectl get pod basic -o jsonpath='{.status.containerStatuses[0].image}{"  restarts="}{.status.containerStatuses[0].restartCount}{"\n"}'

kubectl patch pod basic -p '{"spec":{"containers":[{"name":"web","command":["sleep","10"]}]}}'
# Error: Pod updates may not change fields other than image, activeDeadlineSeconds, tolerations ...

kubectl replace --force -f pod-basic.yaml            # delete + recreate is the way for anything else
```

### Lab 5.13.16 — Ephemeral debug containers

```bash
kubectl get pod basic -o wide
kubectl debug -it basic --image=busybox:1.36 --target=web -- sh
# inside:
ps                                # can see nginx processes of the target container
wget -qO- localhost | head -3     # shares the network namespace
ls /proc/1/root/etc/nginx         # peek at the target's filesystem via /proc
exit

kubectl get pod basic -o jsonpath='{.spec.ephemeralContainers[*].name}{"\n"}'
```

Ephemeral containers can't be removed or restarted once added; they disappear when the Pod does.

### Lab 5.13.17 — Clean up

```bash
kubectl delete namespace ch05
kubectl config set-context --current --namespace=default
kubectl get ns
```

---

## 5.14 Pod Design Checklist

| Item | Recommendation |
|---|---|
| Image | Specific tag or digest; small; scanned; from a trusted registry |
| Resources | Set memory requests **and** limits; set CPU requests; think before setting CPU limits |
| Probes | Readiness always; liveness only for genuinely recoverable hangs; startup for slow starters |
| Shutdown | Handle `SIGTERM`; exec-form entrypoint; `preStop` sleep; adequate grace period |
| Security | `runAsNonRoot`, no privilege escalation, drop all capabilities, read-only root filesystem where possible |
| Config | Environment variables or mounted ConfigMaps/Secrets; no secrets baked into images |
| Logging | Write to stdout/stderr |
| Labels | Recommended `app.kubernetes.io/*` labels for selection and tooling |
| Controllers | Don't run bare Pods for real workloads; use a Deployment/StatefulSet/Job |
| Multi-container | Only for tightly coupled helpers; otherwise separate Pods |
| Statelessness | Keep state in volumes or external stores; assume the Pod can vanish |

---

## 5.15 Common Pitfalls and Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `CrashLoopBackOff` | App exits (bad config, missing dependency, bug), or liveness kills it | `logs --previous`; exit code; examine probes |
| `ImagePullBackOff` | Typo, nonexistent tag, private registry, local image not loaded (kind) | Verify image; add `imagePullSecrets`; `kind load docker-image` |
| Pod `Pending` forever | Insufficient resources, taints, nodeSelector mismatch, unbound PVC | `describe pod` → Events |
| `OOMKilled` (exit 137) | Memory limit too low or leak | Raise limit, profile the app, check JVM/Node heap settings vs limit |
| Running but `0/1` Ready | Readiness probe failing | `describe` → probe failure message; verify path/port |
| Restarts every N seconds | Liveness probe too aggressive or wrong port/path | Loosen thresholds; add startup probe |
| Application slow though CPU is idle on node | CPU limit throttling | Raise/remove CPU limit; monitor throttling |
| Exit code 143 or slow deletions (30s) | App ignores `SIGTERM` (PID 1 problem, shell-form CMD) | Exec form, handle signals, use `tini` |
| `exec` fails: "executable file not found" | Minimal/distroless image | `kubectl debug` with an ephemeral container |
| `CreateContainerConfigError` | Missing ConfigMap/Secret, `runAsNonRoot` conflict | `describe` → Events |
| Port conflict between containers | Two containers listen on the same port in one Pod | Change ports, or split into separate Pods |
| Service works for some Pods only | Pods not Ready, or labels mismatch | `get endpointslice`, compare labels/selectors |
| Env var change not seen | Env vars are read at container start | Restart the Pod (roll out a new one) |
| `memory: 128m` behaves strangely | `m` = milli | Use `Mi` |
| Can't change a Pod field | Pod spec is mostly immutable | Delete and recreate (or update the Deployment template) |
| Terminating forever | Finalizers, stuck volume unmount, node down | `describe`; check node; last resort `--force --grace-period=0` |

---

## 5.16 Exercises

### Exercise 1 — Concept check
1. What do containers in the same Pod share? What don't they share?
2. Why can't two containers in a Pod both listen on port 80?
3. What is the difference between a **liveness** and a **readiness** probe failure?
4. What are the three QoS classes and how does a Pod get each?
5. What happens when a container exceeds (a) its CPU limit and (b) its memory limit?
6. What is the order of events when a Pod is deleted?
7. Why does `CrashLoopBackOff` not tell you *why* the container is crashing?
8. What is the effective resource request of a Pod with init containers?

### Exercise 2 — Manifest from scratch
Write (without copying) a Pod manifest named `notes` with: a `busybox:1.36` container that appends the current time to `/data/notes.txt` every 3 seconds; an `emptyDir` volume mounted at `/data`; a second container `viewer` (`busybox:1.36`) that `tail -F`s that file; memory requests/limits on both; and labels `app=notes`, `tier=demo`. Apply it and view the `viewer` logs.

### Exercise 3 — Predict and verify
For each Pod, predict the final `STATUS` and `RESTARTS` after 60 seconds, then verify:

```yaml
# A: restartPolicy Always;   command: ["sh","-c","exit 0"]
# B: restartPolicy OnFailure; command: ["sh","-c","exit 0"]
# C: restartPolicy Never;     command: ["sh","-c","exit 2"]
# D: restartPolicy Always;    command: ["sh","-c","sleep 3600"] with livenessProbe exec `false`
```

### Exercise 4 — Fix the broken Pod
This Pod never becomes healthy. Find *all* the problems using only `kubectl` and fix them:

```yaml
apiVersion: v1
kind: Pod
metadata:
  name: broken
spec:
  containers:
    - name: web
      image: nginx:1.27-doesnotexist
      ports:
        - containerPort: 80
      resources:
        requests:
          memory: 64m
          cpu: 200
      readinessProbe:
        httpGet:
          path: /health
          port: 8080
```

### Exercise 5 — Memory limit tuning
Run the following, observe `OOMKilled`, and find (by experiment) the smallest memory limit (in steps of 16Mi) that lets it finish. Record the limit and explain why it's above the "data size" of 100 MiB.

```yaml
command: ["python","-c","x = b'x'*(100*1024*1024); print('ok')"]   # image: python:3.12-slim
```

### Exercise 6 — Design probes
A Java service takes up to 90 seconds to start, exposes `/live` (process-only check) and `/ready` (checks a database connection), and needs 20 seconds to drain requests on shutdown. Write the probe configuration, `terminationGracePeriodSeconds`, and `preStop` hook, and justify each number.

### Exercise 7 — Init container pipeline
Build a Pod with two init containers: the first writes `config.json` into a shared volume; the second validates that the file contains the string `"env"` and **fails** otherwise. The main container (`busybox`) prints the file. Demonstrate both the success path and the failure path (change the content so validation fails), and show how to read the failing init container's logs.

### Exercise 8 — Graceful shutdown measurement
Write a Pod whose container traps `SIGTERM`, prints "draining", sleeps for 5 seconds, prints "done", then exits 0. Set `terminationGracePeriodSeconds: 10`. Measure how long `kubectl delete` takes. Then change the sleep to 20 seconds and measure again. What exit code does the container report in each case? (Hint: `kubectl get pod -o jsonpath` on `lastState`/`state.terminated` while the Pod still exists, or use `kubectl delete --wait=false` and inspect quickly.)

### Exercise 9 — Hardened Pod
Take the `nginx:1.27` Pod and run it under a strict security context (`runAsNonRoot`, drop all capabilities, read-only root filesystem, `allowPrivilegeEscalation: false`). It will fail. Get it working (hint: use `nginxinc/nginx-unprivileged:1.27`, listen on port 8080, and provide `emptyDir` volumes for `/tmp` and any other path nginx must write to; find them from the error logs).

### Exercise 10 — Challenge: A tiny "pod doctor"
Write a shell function `pod-doctor <pod>` that prints: phase, node, IP, QoS class, per-container state/reason/exit code/restart count, probe failures and other Warning events for the Pod, and the last 10 log lines of each container (using `--previous` when the container has restarted). Test it against a crash-looping Pod and a Pod with a failing readiness probe.

---

## 5.17 Exercise Solutions

<details>
<summary><strong>Solution 1 — Concept check</strong></summary>

1. **Shared:** network namespace (IP, ports, localhost), volumes that are mounted into them, IPC, hostname (optionally PID namespace). **Not shared:** filesystems (each image root), resource limits, environment variables, restart cycles.
2. They share one network namespace/port space; a port can be bound only once.
3. Liveness failure ⇒ container is **restarted**. Readiness failure ⇒ Pod is **removed from Service endpoints** but keeps running.
4. **Guaranteed** (all containers: CPU and memory requests == limits), **Burstable** (some requests/limits, not Guaranteed), **BestEffort** (none).
5. (a) CPU: **throttled**. (b) Memory: **OOMKilled** (exit 137), then restarted per `restartPolicy`.
6. `deletionTimestamp` set → Pod `Terminating`; endpoints removal and `preStop` run in parallel; `SIGTERM`; wait up to the grace period; `SIGKILL`; object removed.
7. It only says the kubelet is waiting to retry after repeated failures. The cause is in the exit code, `logs --previous`, and Events.
8. `max(highest single init container request, sum of all app container requests)` (per resource); sidecar-style init containers add to the running total.
</details>

<details>
<summary><strong>Solution 2 — Manifest from scratch</strong></summary>

```yaml
apiVersion: v1
kind: Pod
metadata:
  name: notes
  labels: { app: notes, tier: demo }
spec:
  containers:
    - name: writer
      image: busybox:1.36
      command: ["sh", "-c", "while true; do date +%T >> /data/notes.txt; sleep 3; done"]
      resources:
        requests: { memory: 16Mi, cpu: 10m }
        limits:   { memory: 32Mi }
      volumeMounts: [{ name: data, mountPath: /data }]
    - name: viewer
      image: busybox:1.36
      command: ["sh", "-c", "touch /data/notes.txt; tail -F /data/notes.txt"]
      resources:
        requests: { memory: 16Mi, cpu: 10m }
        limits:   { memory: 32Mi }
      volumeMounts: [{ name: data, mountPath: /data }]
  volumes:
    - name: data
      emptyDir: {}
```
```bash
kubectl apply -f notes.yaml
kubectl logs notes -c viewer --tail=5
```
</details>

<details>
<summary><strong>Solution 3 — Predict and verify</strong></summary>

- **A:** `Always` restarts even on exit 0 → cycles between `Completed` and `CrashLoopBackOff`, RESTARTS climbing.
- **B:** `OnFailure` with exit 0 → `Completed`, RESTARTS 0.
- **C:** `Never` with exit 2 → `Error`, RESTARTS 0.
- **D:** liveness `false` always fails → after ~3 failures × period the container is killed and restarted repeatedly; RESTARTS climbs (with growing back-off) and the Pod may show `CrashLoopBackOff`.
</details>

<details>
<summary><strong>Solution 4 — Fix the broken Pod</strong></summary>

Problems:
1. Image tag `1.27-doesnotexist` doesn't exist → `ImagePullBackOff` (`describe` Events). Use `nginx:1.27`.
2. `memory: 64m` means 0.064 bytes → use `64Mi`.
3. `cpu: 200` means 200 cores → Pod would be unschedulable; use `200m`.
4. Readiness probe targets port `8080`, but nginx listens on `80` → probe fails; also `/health` doesn't exist (404) → use `path: /`, `port: 80`.

```yaml
image: nginx:1.27
resources:
  requests: { memory: 64Mi, cpu: 200m }
readinessProbe:
  httpGet: { path: /, port: 80 }
```
</details>

<details>
<summary><strong>Solution 5 — Memory limit tuning</strong></summary>

Loop over limits:
```bash
for m in 96 112 128 144 160 176; do
  kubectl run oomtest --restart=Never --image=python:3.12-slim \
    --overrides="{\"spec\":{\"containers\":[{\"name\":\"oomtest\",\"image\":\"python:3.12-slim\",\"command\":[\"python\",\"-c\",\"x = b'x'*(100*1024*1024); print('ok')\"],\"resources\":{\"limits\":{\"memory\":\"${m}Mi\"}}}]}}"
  sleep 15
  echo "$m Mi -> $(kubectl get pod oomtest -o jsonpath='{.status.containerStatuses[0].state.terminated.reason}')"
  kubectl delete pod oomtest --now >/dev/null
done
```
The threshold is typically ~120–140 MiB. It's above 100 MiB because the container also holds the Python interpreter, imported modules, and (during `b'x' * n`) can briefly hold extra copies of intermediate data. Real memory usage always exceeds "your data size."
</details>

<details>
<summary><strong>Solution 6 — Design probes</strong></summary>

```yaml
terminationGracePeriodSeconds: 40         # preStop (8) + drain (20) + safety margin
containers:
  - name: java
    startupProbe:
      httpGet: { path: /live, port: 8080 }
      periodSeconds: 5
      failureThreshold: 24                 # 24 × 5s = 120s budget > 90s worst-case start
    livenessProbe:
      httpGet: { path: /live, port: 8080 }
      periodSeconds: 10
      timeoutSeconds: 3
      failureThreshold: 3                  # ~30s of a hung process before restart
    readinessProbe:
      httpGet: { path: /ready, port: 8080 }
      periodSeconds: 5
      timeoutSeconds: 3
      failureThreshold: 2                  # quickly shed traffic if the DB link breaks
    lifecycle:
      preStop:
        exec: { command: ["sh", "-c", "sleep 8"] }   # let endpoint removal propagate
```
Justification: startup covers the 90s worst case with margin; liveness checks only the process (`/live`), never the DB; readiness includes the DB so traffic shifts away without restarts; the grace period exceeds preStop + drain time.
</details>

<details>
<summary><strong>Solution 7 — Init container pipeline</strong></summary>

```yaml
apiVersion: v1
kind: Pod
metadata: { name: init-pipeline }
spec:
  initContainers:
    - name: write-config
      image: busybox:1.36
      command: ["sh", "-c", "echo '{\"env\":\"dev\"}' > /cfg/config.json"]
      volumeMounts: [{ name: cfg, mountPath: /cfg }]
    - name: validate
      image: busybox:1.36
      command: ["sh", "-c", "grep -q '\"env\"' /cfg/config.json || { echo 'invalid config: no env key' >&2; exit 1; }"]
      volumeMounts: [{ name: cfg, mountPath: /cfg }]
  containers:
    - name: app
      image: busybox:1.36
      command: ["sh", "-c", "cat /cfg/config.json; sleep 3600"]
      volumeMounts: [{ name: cfg, mountPath: /cfg }]
  volumes:
    - { name: cfg, emptyDir: {} }
```
Failure path: change the first container to write `{"name":"x"}`, delete/recreate the Pod: status `Init:1/2` → `Init:Error`/`Init:CrashLoopBackOff`; read the reason with `kubectl logs init-pipeline -c validate`. The app container never starts.
</details>

<details>
<summary><strong>Solution 8 — Graceful shutdown measurement</strong></summary>

```yaml
apiVersion: v1
kind: Pod
metadata: { name: drain }
spec:
  terminationGracePeriodSeconds: 10
  containers:
    - name: app
      image: busybox:1.36
      command: ["sh", "-c", "trap 'echo draining; sleep 5; echo done; exit 0' TERM; while true; do sleep 1; done"]
```
- With `sleep 5`: `time kubectl delete pod drain` ≈ 6–7s; exit code **0**.
- With `sleep 20`: delete takes ≈ 10s (the grace period); the container is killed by `SIGKILL` → exit code **137**, and "done" is never printed.

Lesson: the grace period must exceed your real shutdown time, including any `preStop` hook.
</details>

<details>
<summary><strong>Solution 9 — Hardened Pod</strong></summary>

```yaml
apiVersion: v1
kind: Pod
metadata: { name: hardened-nginx }
spec:
  securityContext:
    runAsNonRoot: true
    runAsUser: 101
    runAsGroup: 101
    seccompProfile: { type: RuntimeDefault }
  containers:
    - name: nginx
      image: nginxinc/nginx-unprivileged:1.27
      ports: [{ containerPort: 8080 }]
      securityContext:
        allowPrivilegeEscalation: false
        readOnlyRootFilesystem: true
        capabilities: { drop: ["ALL"] }
      volumeMounts:
        - { name: tmp, mountPath: /tmp }
        - { name: cache, mountPath: /var/cache/nginx }
  volumes:
    - { name: tmp,   emptyDir: {} }
    - { name: cache, emptyDir: {} }
```
Diagnose missing writable paths from `kubectl logs` (errors such as `mkdir() "/var/cache/nginx/client_temp" failed (30: Read-only file system)`). Verify with port-forward to 8080.
</details>

<details>
<summary><strong>Solution 10 — pod-doctor (sample)</strong></summary>

```bash
pod-doctor() {
  local p="${1:?pod name}" ns="${2:-$(kubectl config view --minify -o jsonpath='{..namespace}')}"
  ns="${ns:-default}"
  echo "== $ns/$p"
  kubectl -n "$ns" get pod "$p" -o jsonpath='phase={.status.phase} node={.spec.nodeName} ip={.status.podIP} qos={.status.qosClass}{"\n"}'
  echo "== containers"
  kubectl -n "$ns" get pod "$p" -o jsonpath='{range .status.containerStatuses[*]}{.name}{"\tready="}{.ready}{"\trestarts="}{.restartCount}{"\tstate="}{.state}{"\n\tlast="}{.lastState}{"\n"}{end}'
  echo "== warning events"
  kubectl -n "$ns" get events --field-selector involvedObject.name="$p",type=Warning --sort-by=.lastTimestamp | tail -8
  for c in $(kubectl -n "$ns" get pod "$p" -o jsonpath='{.spec.containers[*].name}'); do
    r=$(kubectl -n "$ns" get pod "$p" -o jsonpath="{.status.containerStatuses[?(@.name=='$c')].restartCount}")
    echo "== logs: $c"
    if [ "${r:-0}" -gt 0 ]; then kubectl -n "$ns" logs "$p" -c "$c" --previous --tail=10 2>&1
    else kubectl -n "$ns" logs "$p" -c "$c" --tail=10 2>&1; fi
  done
}
```
</details>

---

## 5.18 Quick Reference Cheat Sheet

```yaml
# ---------- Pod skeleton ----------
apiVersion: v1
kind: Pod
metadata:
  name: NAME
  labels: { app: NAME }
spec:
  restartPolicy: Always|OnFailure|Never
  terminationGracePeriodSeconds: 30
  securityContext: { runAsNonRoot: true, runAsUser: 10001, fsGroup: 10001 }
  initContainers:
    - { name: init, image: busybox:1.36, command: ["sh","-c","..."] }
  containers:
    - name: app
      image: IMG:TAG
      command: [...]              # = ENTRYPOINT
      args: [...]                 # = CMD
      ports: [{ containerPort: 8080 }]
      env: [{ name: K, value: "v" }, { name: N, valueFrom: { fieldRef: { fieldPath: metadata.name } } }]
      resources: { requests: { cpu: 100m, memory: 128Mi }, limits: { memory: 256Mi } }
      startupProbe:   { httpGet: { path: /live,  port: 8080 }, periodSeconds: 5, failureThreshold: 30 }
      livenessProbe:  { httpGet: { path: /live,  port: 8080 }, periodSeconds: 10, failureThreshold: 3 }
      readinessProbe: { httpGet: { path: /ready, port: 8080 }, periodSeconds: 5,  failureThreshold: 3 }
      lifecycle: { preStop: { exec: { command: ["sh","-c","sleep 5"] } } }
      securityContext: { allowPrivilegeEscalation: false, readOnlyRootFilesystem: true, capabilities: { drop: ["ALL"] } }
      volumeMounts: [{ name: tmp, mountPath: /tmp }]
  volumes: [{ name: tmp, emptyDir: {} }]
```

```bash
# ---------- Commands ----------
kubectl run NAME --image=IMG [--port=P] [--env=K=V] [--labels=k=v] [--restart=Never] [-- cmd args]
kubectl run NAME --image=IMG --dry-run=client -o yaml > pod.yaml
kubectl get pod NAME -o wide|yaml|jsonpath=...
kubectl describe pod NAME                          # Events!
kubectl logs NAME [-c C] [--previous] [-f] [--tail=N] [--all-containers]
kubectl exec -it NAME [-c C] -- sh
kubectl debug -it NAME --image=busybox:1.36 --target=C
kubectl debug NAME -it --copy-to=NAME-debug --container=C -- sh
kubectl port-forward pod/NAME LOCAL:REMOTE
kubectl delete pod NAME [--now | --grace-period=0 --force]
kubectl get pod NAME -o jsonpath='{.status.qosClass}'
kubectl get pod NAME -o jsonpath='{.status.containerStatuses[0].lastState.terminated.exitCode}'
kubectl wait --for=condition=Ready pod/NAME --timeout=60s
kubectl replace --force -f pod.yaml                # recreate when fields are immutable
```

**Numbers to remember:** default grace period `30s` · probe defaults: period `10s`, timeout `1s`, failureThreshold `3` · restart back-off `10s → 5m` (resets after 10m) · exit codes: `0` ok, `137` SIGKILL/OOM, `143` SIGTERM · `1000m` = 1 CPU · `Mi`, not `m`, for memory.

---

## 5.19 Chapter Summary

- A **Pod** is the smallest deployable unit: one or more containers sharing a network namespace (one IP, `localhost`) and volumes, scheduled together on one node. Pods are **ephemeral**; controllers keep the desired number alive.
- The Pod lifecycle: **Pending → Running → Succeeded/Failed**, with container states (Waiting/Running/Terminated) and conditions (`PodScheduled`, `Initialized`, `ContainersReady`, `Ready`). `STATUS` text such as `CrashLoopBackOff` is derived and needs `describe`, `logs --previous`, and exit codes to interpret.
- `restartPolicy` (`Always`/`OnFailure`/`Never`) is applied **per Pod by the kubelet on the same node**, with exponential back-off up to five minutes.
- **Requests** drive scheduling; **limits** are enforced: CPU is throttled, memory overage is `OOMKilled`. QoS class (Guaranteed/Burstable/BestEffort) follows from requests and limits.
- **Probes:** *startup* protects slow starters, *liveness* restarts stuck containers, *readiness* gates traffic. Keep liveness cheap and internal.
- **Init containers** run sequentially before the app; **sidecars** (regular or native) extend the main container. Use multi-container Pods only for tightly coupled helpers.
- Shut down gracefully: handle `SIGTERM`, use exec-form entrypoints, add a `preStop` sleep, and size `terminationGracePeriodSeconds` appropriately.
- Harden with `runAsNonRoot`, no privilege escalation, dropped capabilities, and a read-only root filesystem.
- Debug in a fixed order: `get` → `describe` (Events) → `logs` (`--previous`) → `exec`/`debug`.

---

## 5.20 Self-Assessment Quiz

**1.** Two containers in a Pod both try to listen on port 8080. What happens?
A) Kubernetes assigns different ports  B) The second fails to bind  C) They load-balance  D) The Pod is rejected at creation

**2.** A readiness probe starts failing on a running Pod. What happens?
A) Container restarts  B) Pod is deleted  C) Pod is removed from Service endpoints but keeps running  D) Nothing

**3.** Which memory value means 256 mebibytes?
A) `256m`  B) `256M`  C) `256Mi`  D) `256MB`

**4.** A container's limit is `memory: 100Mi` and it allocates 300 MiB. What is the outcome and exit code?

**5.** Which QoS class does a Pod get if all containers have CPU and memory requests equal to limits?

**6.** What's the effective restart behavior of a container that exits 0 under `restartPolicy: OnFailure`?

**7.** You see `Init:1/3`. What does it mean, and how do you see its logs?

**8.** Why does deleting a Pod running `sleep 3600` as PID 1 take a full 30 seconds?

**9.** True or false: `containerPort` in the Pod spec opens the port for other Pods.

**10.** Which probe should you add to give a slow-starting app 5 minutes to start without weakening its liveness check afterward?

**11.** Which of these Pod fields can you change on a running Pod?
A) `command`  B) `containers[0].image`  C) `restartPolicy`  D) `volumes`

**12.** In what order do these run when a Pod terminates: SIGTERM, preStop, SIGKILL?

<details>
<summary><strong>Answers</strong></summary>

1. **B**: they share one network namespace; the second fails to bind (CrashLoopBackOff).
2. **C**.
3. **C** (`Mi` = mebibytes; `256m` = 0.256 bytes).
4. It's **OOMKilled**, exit code **137**; restarted according to `restartPolicy`.
5. **Guaranteed**.
6. It is **not restarted**: it ends `Completed`.
7. The second of three init containers is running (or the first finished). `kubectl logs <pod> -c <init-container-name>`.
8. `sleep` as PID 1 ignores `SIGTERM`, so the kubelet waits out the whole grace period, then sends `SIGKILL`.
9. **False**: it's documentation; the app must actually listen.
10. A **startup probe** (for example `failureThreshold: 30`, `periodSeconds: 10`).
11. **B**: image is one of the few mutable fields.
12. **preStop → SIGTERM → (after grace period) SIGKILL.**
</details>

---

## 5.21 Further Reading

- Pods: <https://kubernetes.io/docs/concepts/workloads/pods/>
- Pod Lifecycle: <https://kubernetes.io/docs/concepts/workloads/pods/pod-lifecycle/>
- Configure Liveness, Readiness and Startup Probes: <https://kubernetes.io/docs/tasks/configure-pod-container/configure-liveness-readiness-startup-probes/>
- Init Containers: <https://kubernetes.io/docs/concepts/workloads/pods/init-containers/>
- Sidecar Containers: <https://kubernetes.io/docs/concepts/workloads/pods/sidecar-containers/>
- Resource Management for Pods and Containers: <https://kubernetes.io/docs/concepts/configuration/manage-resources-containers/>
- Pod Quality of Service Classes: <https://kubernetes.io/docs/concepts/workloads/pods/pod-qos/>
- Container Lifecycle Hooks: <https://kubernetes.io/docs/concepts/containers/container-lifecycle-hooks/>
- Downward API: <https://kubernetes.io/docs/concepts/workloads/pods/downward-api/>
- Debug Running Pods: <https://kubernetes.io/docs/tasks/debug/debug-application/debug-running-pod/>
- Distributed systems patterns paper: *Design patterns for container-based distributed systems* (Burns & Oppenheimer)

---

## Cleanup Checklist (before Chapter 6)

- [ ] Namespace `ch05` deleted; context namespace back to `default`
- [ ] `kubectl get pods -A` shows only system Pods
- [ ] You can explain the difference between liveness, readiness, and startup probes without notes
- [ ] Manifests saved in `~/k8s-course/ch05/`

**Next up → Chapter 6: ReplicaSets and Deployments**
