# Chapter 6: ReplicaSets and Deployments

> **Part 2 — Core Workloads** | Estimated time: 6–7 hours | Level: Beginner → Intermediate

## What you will learn

By the end of this chapter you will be able to:

- Explain why bare Pods aren't enough and how controllers keep desired state
- Describe how a **ReplicaSet** works: selectors, ownership, adoption, and scaling
- Create and manage **Deployments**, and explain how they use ReplicaSets and `pod-template-hash`
- Configure **rolling updates** (`maxSurge`, `maxUnavailable`, `minReadySeconds`) and the **Recreate** strategy
- Roll out, pause, resume, restart, inspect history, and **roll back** safely
- Diagnose stuck rollouts using conditions and `progressDeadlineSeconds`
- Scale workloads manually, and know how this interacts with autoscalers
- Implement **zero-downtime** deployments and basic **canary** and **blue/green** patterns using plain Deployments and Services
- Avoid common selector, label, and rollout pitfalls

## Prerequisites

- Chapters 1–5 completed (especially Pods, probes, and `kubectl` fundamentals)
- The `kind-dev` cluster running with all nodes `Ready`

---

## 6.1 Why We Need Controllers

In Chapter 5 you saw that a bare Pod:

- Is **not recreated** if you delete it or its node dies
- Can't be **scaled** (you'd create copies by hand)
- Can't be **updated** (most fields are immutable)

Kubernetes solves this with **workload controllers**. You declare *"I want N copies of this Pod template"*, and a controller continuously reconciles reality with that declaration (Chapter 2's control loop).

| Controller | Purpose | Chapter |
|---|---|---|
| **ReplicaSet** | Keep N identical Pods running | This chapter |
| **Deployment** | Manage ReplicaSets: rolling updates, rollbacks, scaling for **stateless** apps | This chapter |
| **StatefulSet** | Pods with stable identity and storage | 12 |
| **DaemonSet** | One Pod per node | 13 |
| **Job / CronJob** | Run-to-completion and scheduled tasks | 13 |

```
  Deployment  ──manages──►  ReplicaSet  ──manages──►  Pods
  (rollouts,                (keeps N Pods            (run containers)
   rollbacks)                 alive)
```

> **Rule:** In day-to-day work you almost always create **Deployments** (for stateless apps). You rarely create ReplicaSets directly, but you must understand them, because a Deployment is built from them.

---

## 6.2 ReplicaSets

### 6.2.1 What a ReplicaSet does

A ReplicaSet ensures that a specified number of Pod replicas matching a **label selector** are running at any moment.

```yaml
apiVersion: apps/v1
kind: ReplicaSet
metadata:
  name: rs-demo
spec:
  replicas: 3                       # desired number of Pods
  selector:                         # which Pods does this RS own?
    matchLabels:
      app: rs-demo
  template:                         # how to create new Pods
    metadata:
      labels:
        app: rs-demo                # MUST match the selector above
    spec:
      containers:
        - name: nginx
          image: nginx:1.27
```

Three essential parts:

| Part | Role |
|---|---|
| `replicas` | Desired count |
| `selector` | Identifies the Pods to count/manage |
| `template` | Blueprint for new Pods (a Pod spec with metadata) |

### 6.2.2 The reconciliation loop

```
 loop:
   matching = Pods that match selector (and are owned by / adoptable by this RS)
   if len(matching) < replicas:  create (replicas - len) Pods from template
   if len(matching) > replicas:  delete (len - replicas) Pods
```

- New Pods get names `<rs-name>-<random5>` and an `ownerReferences` entry pointing to the ReplicaSet
- When **scaling down**, Kubernetes prefers to delete Pods that are unscheduled, not ready, recently created, or restarting, so it isn't random
- Deleting a Pod causes an immediate replacement (the RS sees `actual < desired`)

### 6.2.3 Selectors decide ownership, not names

A ReplicaSet manages **any Pod whose labels match its selector** and that has no other controller owner:

- A **bare Pod** with matching labels gets **adopted** (the RS sets itself as owner) and may be counted or even deleted as "excess"
- **Removing or changing a Pod's label** releases it from the ReplicaSet; the RS then creates a replacement. This is a handy debugging trick: the "quarantined" Pod stays alive for inspection while traffic and capacity are restored
- The `template.metadata.labels` **must** satisfy the selector, or the API server rejects the object

### 6.2.4 Deleting and orphaning

```bash
kubectl delete rs rs-demo                     # deletes RS and its Pods (cascading delete)
kubectl delete rs rs-demo --cascade=orphan    # deletes ONLY the RS; Pods keep running, ownerless
```

Re-creating a ReplicaSet with the same selector re-adopts orphaned Pods, so no restart is needed.

### 6.2.5 The limitation that motivates Deployments

A ReplicaSet does **not** update existing Pods when you change its template. It only affects *newly created* Pods. There is no rollout, no history, and no rollback. That is the Deployment's job.

---

## 6.3 Deployments

A **Deployment** declares the desired state for a set of stateless Pods and manages **ReplicaSets** to reach it, providing:

- **Declarative updates** with rolling strategy
- **Rollback** to previous revisions
- **Scaling**
- **Pause/resume** for batching changes
- **Status reporting** (progress, availability)

### 6.3.1 Anatomy

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: web
  labels:
    app: web
spec:
  replicas: 4
  revisionHistoryLimit: 10          # old ReplicaSets kept for rollback (default 10)
  progressDeadlineSeconds: 600      # mark rollout as failed if no progress (default 600)
  minReadySeconds: 0                # Pod must be Ready this long to count as available
  paused: false
  selector:
    matchLabels:
      app: web                      # immutable after creation (apps/v1)
  strategy:
    type: RollingUpdate             # or Recreate
    rollingUpdate:
      maxSurge: 25%                 # extra Pods allowed above desired during update
      maxUnavailable: 25%           # Pods allowed to be unavailable during update
  template:                         # the Pod template; changes here trigger a rollout
    metadata:
      labels:
        app: web
    spec:
      containers:
        - name: nginx
          image: nginx:1.27
          ports:
            - containerPort: 80
          readinessProbe:
            httpGet: { path: /, port: 80 }
```

### 6.3.2 What triggers a rollout?

**Only changes to `.spec.template`** (image, env, resources, probes, labels/annotations *inside the template*, and so on) create a new revision.

| Change | New rollout? |
|---|---|
| `spec.template.spec.containers[].image` | ✅ Yes |
| Env vars, resources, probes, command in the template | ✅ Yes |
| Labels/annotations under `spec.template.metadata` | ✅ Yes |
| `spec.replicas` (scaling) | ❌ No |
| Deployment's own `metadata.labels/annotations` | ❌ No |
| `strategy`, `minReadySeconds`, `revisionHistoryLimit`, `progressDeadlineSeconds` | ❌ No |

### 6.3.3 How a Deployment uses ReplicaSets

Every distinct Pod template gets its own ReplicaSet. The Deployment controller adds a **`pod-template-hash`** label (a hash of the template) to the ReplicaSet's selector and to its Pods so different revisions never overlap.

```
 Deployment web (template v2)
   ├── ReplicaSet web-7c5d9f6b9   (hash of template v2)   replicas: 4   ← current
   │      ├── Pod web-7c5d9f6b9-abcde
   │      └── ...
   └── ReplicaSet web-5b8f4d7c66  (hash of template v1)   replicas: 0   ← kept for rollback
```

Each ReplicaSet carries the annotation `deployment.kubernetes.io/revision: "N"`. Old ReplicaSets (scaled to 0) are your rollback history; `revisionHistoryLimit` bounds how many are kept. Setting it to `0` disables rollback.

---

## 6.4 Update Strategies

### 6.4.1 RollingUpdate (default)

Gradually replaces old Pods with new ones so the app remains available.

Two knobs, each an absolute number or a percentage of `replicas`:

| Setting | Meaning | Rounding | Default |
|---|---|---|---|
| `maxSurge` | How many Pods **above** the desired count may exist during the update | rounds **up** | 25% |
| `maxUnavailable` | How many Pods **below** the desired count may be unavailable | rounds **down** | 25% |

They cannot both be `0`.

**Example: `replicas: 4`, defaults (25%/25%)** → `maxSurge = 1`, `maxUnavailable = 1`. At all times: total Pods ≤ 5 and available Pods ≥ 3.

```
 Start:      old: 4                       new: 0      (total 4)
 Step 1:     old: 3 (1 terminating)       new: 2      (surge 1 + unavailable 1 ⇒ create 2, remove 1)
 Step 2:     old: 2                       new: 3      as new Pods become Ready
 Step 3:     old: 0..1                    new: 4
 Done:       old: 0                       new: 4
```

(The controller moves as fast as the limits and readiness allow, interleaving scale-up of the new ReplicaSet and scale-down of the old.)

**Common configurations**

| Goal | Configuration | Trade-off |
|---|---|---|
| **Zero-downtime, keep full capacity** | `maxUnavailable: 0`, `maxSurge: 1` (or 25%) | Needs spare cluster capacity for the surge Pods; needs a **readiness probe** |
| **Faster rollout** | Higher `maxSurge` (e.g. 50–100%) | More temporary resource use |
| **Resource-constrained** | `maxSurge: 0`, `maxUnavailable: 1` | Temporarily reduced capacity |
| **Careful/slow** | `maxSurge: 1`, `maxUnavailable: 0`, plus `minReadySeconds: 30` | Slow but safe |

### 6.4.2 `minReadySeconds`

A new Pod must stay Ready for this many seconds before it counts as **available**. It slows the rollout and catches Pods that become Ready and then crash shortly afterward.

### 6.4.3 Recreate

Kills **all** old Pods first, then creates new ones.

```yaml
strategy:
  type: Recreate
```

- ✅ Simple; guarantees old and new versions never run together (needed for apps that can't tolerate two versions, e.g. incompatible schema or single-writer volumes)
- ❌ **Downtime** between old Pods stopping and new Pods becoming Ready

### 6.4.4 Readiness is what makes rolling updates safe

The Deployment controller decides whether a new Pod is "available" by its **readiness**. Without a readiness probe, a container is Ready the moment it starts, so traffic can be sent (and old Pods removed) **before the app can serve**. Always define readiness probes for Deployments (Chapter 5).

---

## 6.5 Managing Rollouts

### 6.5.1 Triggering an update

```bash
# Declarative (best): edit the manifest, then
kubectl apply -f web.yaml

# Imperative
kubectl set image deployment/web nginx=nginx:1.27      # container-name=image
kubectl set env deployment/web LOG_LEVEL=debug
kubectl set resources deployment/web --limits=memory=256Mi
kubectl edit deployment web
kubectl patch deployment web -p '{"spec":{"template":{"metadata":{"annotations":{"rev":"2"}}}}}'
```

### 6.5.2 Watching and controlling

```bash
kubectl rollout status deployment/web                   # blocks until done; non-zero exit on failure
kubectl rollout status deployment/web --timeout=120s
kubectl rollout history deployment/web                  # list revisions
kubectl rollout history deployment/web --revision=2     # show a revision's template
kubectl rollout undo deployment/web                     # back to the previous revision
kubectl rollout undo deployment/web --to-revision=1
kubectl rollout pause deployment/web                    # stop reacting to template changes
kubectl rollout resume deployment/web                   # apply all batched changes as ONE rollout
kubectl rollout restart deployment/web                  # rolling restart with the same template
```

### 6.5.3 Recording why (change cause)

`CHANGE-CAUSE` in `rollout history` comes from the annotation `kubernetes.io/change-cause`. (The old `--record` flag is deprecated; set the annotation instead.)

```bash
kubectl annotate deployment/web kubernetes.io/change-cause="upgrade nginx to 1.27" --overwrite
```

In GitOps flows, put the commit SHA or ticket ID there.

### 6.5.4 What `rollout undo` really does

It doesn't "revert" the object; it **sets the Deployment's template back to the older ReplicaSet's template**. The old ReplicaSet is scaled up and the current one down using the same rolling strategy. The revision numbers keep increasing: rolling back from revision 3 to 2 produces a **new revision 4** that equals the old revision 2 (revision 2 is consumed and reused).

> **GitOps warning:** if your source of truth is a Git repository, an `undo` done by hand will be overwritten by the next sync. Revert in Git instead.

### 6.5.5 `restart`

`kubectl rollout restart` adds/updates the annotation `kubectl.kubernetes.io/restartedAt` in the Pod template, creating a new ReplicaSet: Pods are replaced gradually (respecting the strategy). Use it after changing a ConfigMap that is consumed via environment variables, or to recycle Pods.

### 6.5.6 Pause and resume: batching changes

Each template change would otherwise trigger its own rollout. Pause, make several edits, then resume for a single rollout.

```bash
kubectl rollout pause deployment/web
kubectl set image deployment/web nginx=nginx:1.27
kubectl set resources deployment/web --requests=cpu=50m
kubectl rollout resume deployment/web        # one rollout containing everything
```

---

## 6.6 Deployment Status and Conditions

```bash
kubectl get deployment web
# NAME   READY   UP-TO-DATE   AVAILABLE   AGE
# web    4/4     4            4           5m
```

| Column | Meaning |
|---|---|
| `READY` | ready replicas / desired |
| `UP-TO-DATE` | replicas on the **latest** template |
| `AVAILABLE` | replicas Ready for at least `minReadySeconds` |

**Status fields:** `replicas`, `updatedReplicas`, `readyReplicas`, `availableReplicas`, `unavailableReplicas`, `observedGeneration`, `conditions`.

**Conditions**

| Type | Status/Reason | Meaning |
|---|---|---|
| `Available` | `True` (`MinimumReplicasAvailable`) | Minimum required Pods are available |
| `Progressing` | `True` (`NewReplicaSetCreated`, `ReplicaSetUpdated`) | Rollout in progress |
| `Progressing` | `True` (`NewReplicaSetAvailable`) | Rollout **complete** |
| `Progressing` | `False` (`ProgressDeadlineExceeded`) | **Rollout stuck** for longer than `progressDeadlineSeconds` |
| `ReplicaFailure` | `True` | Can't create Pods (quota, admission, etc.) |

### 6.6.1 Stuck rollouts

If new Pods never become Ready (bad image, failing probe, insufficient resources, missing ConfigMap, quota exceeded), then:

- Kubernetes **does not auto-rollback**
- With `maxUnavailable: 0` or small values, **old Pods keep serving**; the rollout simply stalls
- After `progressDeadlineSeconds` the condition flips to `ProgressDeadlineExceeded` and `kubectl rollout status` exits non-zero. This is the signal for CI/CD to trigger a rollback

```bash
kubectl rollout status deployment/web --timeout=120s || kubectl rollout undo deployment/web
```

**Diagnosis order:** `kubectl get rs,pods` → `kubectl describe deployment` (conditions/events) → `kubectl describe pod <new pod>` → `kubectl logs <new pod>`.

---

## 6.7 Scaling

```bash
kubectl scale deployment web --replicas=6              # imperative
kubectl scale deployment web --replicas=0              # stop everything but keep the definition
kubectl scale deployment web --current-replicas=6 --replicas=8     # only if currently 6 (safety check)
# Declarative: change spec.replicas in the file and apply
```

- Scaling **doesn't** create a new revision or ReplicaSet
- If a **HorizontalPodAutoscaler** manages the Deployment (Chapter 15), **remove `replicas:` from the manifest** or every `apply` will fight the autoscaler
- Scaling to 0 is a cheap way to "turn off" an app (no Pods, no cost, config preserved)

---

## 6.8 Labels and Selectors: Rules and Traps

1. `spec.selector` **must match** `spec.template.metadata.labels` (the API rejects it otherwise)
2. `spec.selector` is **immutable** in `apps/v1`. To change it, create a new Deployment
3. **Never let two controllers' selectors overlap.** They'd fight over Pods. If two Deployments have `app: web` in their selectors, each will adopt the other's Pods
4. Add a distinguishing label (`track`, `version`, `color`) when running multiple Deployments that share an app label (canary and blue/green)
5. Don't put changing values (like the version) in the selector; keep the selector stable and put versions in other labels
6. A **Service** selects Pods by labels independently of Deployments (Chapter 7); that's why deployments and Services can be evolved separately

---

## 6.9 Deployment Patterns with Plain Kubernetes Objects

### 6.9.1 Canary (by replica ratio)

Run a small "canary" Deployment next to the stable one. A Service selects the **shared** label, so traffic splits roughly by Pod count.

```
                  Service (selector: app=web)
                     │
     ┌───────────────┴───────────────┐
     ▼ 3 Pods (track=stable)         ▼ 1 Pod (track=canary)
  Deployment web-stable           Deployment web-canary
  (selector: app=web,track=stable) (selector: app=web,track=canary)
     ≈ 75% of requests               ≈ 25% of requests
```

If the canary looks healthy, update the stable Deployment and delete the canary. This is crude (ratio ties to replica count and L4 balancing), but requires no extra tools. Fine-grained traffic weights need Ingress/Gateway or service-mesh features (Chapters 8, 21, 24).

### 6.9.2 Blue/Green (Service selector switch)

Run two full Deployments (`blue` = current, `green` = new). Test `green` privately, then flip the Service selector.

```bash
kubectl patch service web -p '{"spec":{"selector":{"app":"web","color":"green"}}}'
```

- ✅ Instant cutover and instant rollback (flip back)
- ❌ Needs double the capacity during the switch; databases/schema changes need care

---

## 6.10 Best Practices

| Practice | Why |
|---|---|
| Always define **readiness probes** | Rolling updates rely on them for safe traffic shifting |
| Use **`maxUnavailable: 0`** with `maxSurge` ≥ 1 for critical services | No capacity loss during updates |
| **Pin image tags/digests**; never `latest` | Reproducible rollouts and meaningful rollbacks |
| Set **resource requests** | Scheduler needs them; surge Pods must fit |
| Keep `revisionHistoryLimit` reasonable (5–10) | Rollback ability without clutter |
| Record **change-cause** (or use GitOps commit history) | Know why each revision exists |
| Use `rollout status` (with a timeout) in CI/CD | Fail the pipeline when a rollout stalls |
| Set `progressDeadlineSeconds` to fit your app's startup time | Detect failures at a sensible time |
| Handle `SIGTERM`, add `preStop` sleep, right-size grace period | Avoid dropped requests when old Pods terminate |
| Use **PodDisruptionBudgets** (Chapter 16) and **topology spread** (Chapter 14) | Survive node drains and zone failures |
| Don't mix `kubectl edit`/`scale` with `apply` | Avoid drift (Chapter 4) |
| Keep selectors stable and unique | Prevent Pod adoption fights |

---

## 6.11 Hands-On Lab

> Uses the `kind-dev` cluster. Start clean:

```bash
mkdir -p ~/k8s-course/ch06 && cd ~/k8s-course/ch06
kubectl create namespace ch06
kubectl config set-context --current --namespace=ch06
kubectl config current-context           # kind-dev
```

### Lab 6.11.1 — ReplicaSet basics

**`rs.yaml`**

```yaml
apiVersion: apps/v1
kind: ReplicaSet
metadata:
  name: rs-demo
spec:
  replicas: 3
  selector:
    matchLabels:
      app: rs-demo
  template:
    metadata:
      labels:
        app: rs-demo
    spec:
      containers:
        - name: nginx
          image: nginx:1.27
```

```bash
kubectl apply -f rs.yaml
kubectl get rs,pods -l app=rs-demo
kubectl get pods -l app=rs-demo -o jsonpath='{.items[0].metadata.ownerReferences[0].kind}/{.items[0].metadata.ownerReferences[0].name}{"\n"}'

# Self-healing
kubectl delete pod $(kubectl get pod -l app=rs-demo -o name | head -1)
kubectl get pods -l app=rs-demo                # a replacement appears immediately

# Scaling
kubectl scale rs rs-demo --replicas=5
kubectl get pods -l app=rs-demo
kubectl scale rs rs-demo --replicas=3
```

**Adoption: a stray Pod with matching labels gets absorbed and then trimmed**

```bash
kubectl get pods -l app=rs-demo -w &           # watch in background
kubectl run stray --image=nginx:1.27 --labels=app=rs-demo
sleep 15; kill %1
kubectl get pods --show-labels
kubectl get pod stray -o jsonpath='{.metadata.ownerReferences[0].name}{"\n"}' 2>/dev/null || echo "stray was deleted as excess"
```

The RS adopted `stray` (owner set), counted 4 Pods for a desired 3, and deleted one of them.

**Quarantine trick: relabel a Pod to release it**

```bash
POD=$(kubectl get pod -l app=rs-demo -o name | head -1)
kubectl label $POD app=quarantined --overwrite
kubectl get pods --show-labels                 # RS created a replacement; the quarantined Pod lives on
kubectl get $POD -o jsonpath='{.metadata.ownerReferences}{"\n"}'   # empty: no longer owned
kubectl delete $POD
```

**Orphan and re-adopt**

```bash
kubectl delete rs rs-demo --cascade=orphan
kubectl get pods -l app=rs-demo                # Pods still running, ownerless
kubectl apply -f rs.yaml                       # new RS with same selector
kubectl get pods -l app=rs-demo                # same Pods (same names/ages): adopted, none created
```

**Why ReplicaSets alone aren't enough**

```bash
kubectl set image rs/rs-demo nginx=nginx:1.27.1
kubectl get pods -l app=rs-demo -o jsonpath='{range .items[*]}{.metadata.name}{"\t"}{.spec.containers[0].image}{"\n"}{end}'
# Existing Pods still run 1.27: the RS doesn't update them.
kubectl delete pod $(kubectl get pod -l app=rs-demo -o name | head -1)
kubectl get pods -l app=rs-demo -o jsonpath='{range .items[*]}{.metadata.name}{"\t"}{.spec.containers[0].image}{"\n"}{end}'
# Only the replacement uses 1.27.1: manual, uncontrolled rollout.
kubectl delete rs rs-demo
```

### Lab 6.11.2 — Your first Deployment and the ownership chain

**`web.yaml`**

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: web
  labels:
    app: web
spec:
  replicas: 4
  revisionHistoryLimit: 5
  minReadySeconds: 5
  selector:
    matchLabels:
      app: web
  strategy:
    type: RollingUpdate
    rollingUpdate:
      maxSurge: 1
      maxUnavailable: 0
  template:
    metadata:
      labels:
        app: web
    spec:
      containers:
        - name: nginx
          image: nginx:1.26
          ports:
            - containerPort: 80
          readinessProbe:
            httpGet: { path: /, port: 80 }
            periodSeconds: 2
          resources:
            requests: { cpu: 25m, memory: 32Mi }
            limits: { memory: 64Mi }
---
apiVersion: v1
kind: Service
metadata:
  name: web
spec:
  selector:
    app: web
  ports:
    - port: 80
      targetPort: 80
```

```bash
kubectl apply -f web.yaml
kubectl rollout status deployment/web
kubectl get deploy,rs,pods -l app=web -o wide
kubectl get pods -l app=web --show-labels        # note the pod-template-hash label

# Ownership chain
kubectl get rs -l app=web -o jsonpath='{.items[0].metadata.ownerReferences[0].kind}/{.items[0].metadata.ownerReferences[0].name}{"\n"}'
kubectl get rs -l app=web -o jsonpath='{.items[0].metadata.annotations.deployment\.kubernetes\.io/revision}{"\n"}'
kubectl describe deployment web | sed -n '1,30p'
```

If `kubectl tree` (krew) is installed: `kubectl tree deployment web`.

### Lab 6.11.3 — A rolling update under live traffic (zero downtime)

Start a client that continuously calls the Service and records the status code:

```bash
kubectl run load --image=curlimages/curl --restart=Never -- \
  sh -c 'while true; do curl -s -o /dev/null -m 2 -w "%{http_code}\n" http://web; sleep 0.1; done'
kubectl wait --for=condition=Ready pod/load --timeout=60s
```

In **terminal 2**, watch the ReplicaSets and Pods:

```bash
kubectl get rs -l app=web -w
# (and in a third terminal) kubectl get pods -l app=web -w
```

In **terminal 1**, trigger the update and record why:

```bash
kubectl set image deployment/web nginx=nginx:1.27
kubectl annotate deployment/web kubernetes.io/change-cause="upgrade nginx 1.26 -> 1.27"
kubectl rollout status deployment/web
```

Observe:
- A **new ReplicaSet** appears (scaled up by 1 at a time, because `maxSurge: 1`)
- The **old ReplicaSet** scales down only after a new Pod is Ready (`maxUnavailable: 0`), and never more than 5 Pods exist in total
- The total number of Ready Pods never drops below 4

Now check the client's experience:

```bash
kubectl logs load | sort | uniq -c              # expect only "200"
kubectl run check --rm -it --restart=Never --image=curlimages/curl -- curl -sI http://web | grep -i server
kubectl rollout history deployment/web
kubectl get rs -l app=web                       # old RS kept at 0 replicas for rollback
```

### Lab 6.11.4 — Recreate strategy causes downtime

```bash
kubectl delete pod load --now
kubectl patch deployment web -p '{"spec":{"strategy":{"type":"Recreate","rollingUpdate":null}}}'

kubectl run load --image=curlimages/curl --restart=Never -- \
  sh -c 'while true; do curl -s -o /dev/null -m 1 -w "%{http_code}\n" http://web; sleep 0.1; done'
sleep 5

kubectl set image deployment/web nginx=nginx:1.26        # triggers a Recreate rollout
kubectl get pods -l app=web -w                           # ALL old Pods terminate, then new ones start (Ctrl+C)
kubectl rollout status deployment/web

kubectl logs load | sort | uniq -c                       # a run of "000" (connection failed): downtime
kubectl delete pod load --now
```

Switch back to a rolling strategy by re-applying `web.yaml`:

```bash
kubectl apply -f web.yaml
kubectl rollout status deployment/web
kubectl get deployment web -o jsonpath='{.spec.strategy}{"\n"}'
```

### Lab 6.11.5 — A failed rollout and rollback

```bash
kubectl set image deployment/web nginx=nginx:doesnotexist
kubectl rollout status deployment/web --timeout=30s; echo "exit code: $?"      # times out; exit code 1

kubectl get rs,pods -l app=web                # new RS with 1 Pod in ErrImagePull; old Pods all still Running
kubectl describe deployment web | tail -12    # Progressing condition and events
kubectl describe pod -l app=web | grep -B2 -A6 "Failed to pull" | head -20
```

Note that traffic is unaffected. `maxUnavailable: 0` kept every old Pod alive. Now roll back:

```bash
kubectl rollout history deployment/web
kubectl rollout undo deployment/web
kubectl rollout status deployment/web
kubectl rollout history deployment/web        # the bad revision is gone; the good one got a NEW number
kubectl get deployment web -o jsonpath='{.spec.template.spec.containers[0].image}{"\n"}'

# Roll back to a specific revision
kubectl rollout history deployment/web --revision=1
kubectl rollout undo deployment/web --to-revision=1
kubectl rollout status deployment/web
```

### Lab 6.11.6 — Progress deadline detection

```bash
kubectl patch deployment web -p '{"spec":{"progressDeadlineSeconds":30}}'   # not a template change: no rollout
kubectl set image deployment/web nginx=nginx:doesnotexist
sleep 45
kubectl get deployment web -o jsonpath='{range .status.conditions[*]}{.type}={.status}  {.reason}{"\n"}{end}'
# Progressing=False  ProgressDeadlineExceeded
kubectl rollout status deployment/web --timeout=5s; echo "exit: $?"

kubectl rollout undo deployment/web
kubectl rollout status deployment/web
kubectl get deployment web -o jsonpath='{range .status.conditions[*]}{.type}={.status}  {.reason}{"\n"}{end}'
# Progressing=True  NewReplicaSetAvailable
kubectl patch deployment web -p '{"spec":{"progressDeadlineSeconds":600}}'
```

### Lab 6.11.7 — Pause, batch, resume; and restart

```bash
kubectl rollout history deployment/web | tail -3

kubectl rollout pause deployment/web
kubectl set image deployment/web nginx=nginx:1.27
kubectl set resources deployment/web --requests=cpu=30m,memory=32Mi
kubectl set env deployment/web LOG_LEVEL=debug
kubectl get rs -l app=web                     # nothing new yet
kubectl rollout status deployment/web --timeout=5s || echo "paused"

kubectl rollout resume deployment/web
kubectl rollout status deployment/web
kubectl rollout history deployment/web | tail -3     # exactly ONE new revision for three edits

# Rolling restart (same template, new annotation)
kubectl rollout restart deployment/web
kubectl rollout status deployment/web
kubectl get deployment web -o jsonpath='{.spec.template.metadata.annotations}{"\n"}'
```

### Lab 6.11.8 — Scaling and its (non-)effects

```bash
kubectl scale deployment web --replicas=8
kubectl get rs -l app=web                     # same RS scaled up; no new revision
kubectl rollout history deployment/web | tail -2
kubectl scale deployment web --replicas=2
kubectl scale deployment web --replicas=0     # stop the app
kubectl get pods -l app=web
kubectl scale deployment web --replicas=4
kubectl rollout status deployment/web
```

**Try:** with 8 replicas and `maxSurge: 25%`, `maxUnavailable: 25%` (set them via patch), watch a rollout (`rollout restart`) and predict the max/min Pod counts (surge = 2, unavailable = 2).

### Lab 6.11.9 — Canary release with two Deployments

```bash
cat > canary.yaml <<'EOF'
apiVersion: apps/v1
kind: Deployment
metadata: { name: shop-stable }
spec:
  replicas: 3
  selector:
    matchLabels: { app: shop, track: stable }
  template:
    metadata:
      labels: { app: shop, track: stable }
    spec:
      containers:
        - name: echo
          image: hashicorp/http-echo:1.0
          args: ["-text=v1-stable"]
          ports: [{ containerPort: 5678 }]
---
apiVersion: apps/v1
kind: Deployment
metadata: { name: shop-canary }
spec:
  replicas: 1
  selector:
    matchLabels: { app: shop, track: canary }
  template:
    metadata:
      labels: { app: shop, track: canary }
    spec:
      containers:
        - name: echo
          image: hashicorp/http-echo:1.0
          args: ["-text=v2-canary"]
          ports: [{ containerPort: 5678 }]
---
apiVersion: v1
kind: Service
metadata: { name: shop }
spec:
  selector: { app: shop }              # matches BOTH tracks
  ports: [{ port: 80, targetPort: 5678 }]
EOF
kubectl apply -f canary.yaml
kubectl rollout status deployment/shop-stable && kubectl rollout status deployment/shop-canary
kubectl get pods -l app=shop --show-labels

# Send 40 requests and count the answers
kubectl run tally --rm -it --restart=Never --image=curlimages/curl -- \
  sh -c 'for i in $(seq 1 40); do curl -s http://shop; done | sort | uniq -c'
```

Expect roughly 3:1 (about 30 vs 10). Shift the ratio by scaling:

```bash
kubectl scale deployment shop-canary --replicas=3       # ~50/50
kubectl scale deployment shop-stable --replicas=1       # ~75% canary
# "Promote": make stable run v2, then delete the canary
kubectl set image deployment/shop-stable echo=hashicorp/http-echo:1.0    # (imagine a new image tag here)
kubectl delete deployment shop-canary
```

**Blue/green flip (same idea, selector switch):**

```bash
kubectl patch service shop -p '{"spec":{"selector":{"app":"shop","track":"canary"}}}'   # send everyone to the "other" track
kubectl patch service shop -p '{"spec":{"selector":{"app":"shop"}}}'
```

### Lab 6.11.10 — Selector overlap disaster (learn it here, not in production)

```bash
kubectl create deployment overlap-a --image=nginx:1.27 --replicas=2
kubectl create deployment overlap-b --image=nginx:1.27 --replicas=2
kubectl get pods --show-labels | grep overlap      # each has its own app=overlap-x label: fine

# Make B's Pods match A's selector by relabeling one of them
kubectl label pod -l app=overlap-b app=overlap-a --overwrite
kubectl get pods --show-labels | grep overlap
kubectl get rs | grep overlap
```

A's ReplicaSet now sees more Pods than desired and may delete some, while B's ReplicaSet recreates replacements: a tug of war visible in `kubectl get pods -w`. Clean up:

```bash
kubectl delete deployment overlap-a overlap-b
```

### Lab 6.11.11 — Clean up

```bash
kubectl delete namespace ch06
kubectl config set-context --current --namespace=default
```

---

## 6.12 Common Pitfalls and Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `selector` does not match template labels error | Labels mismatch in the manifest | Make `spec.selector.matchLabels` ⊆ `template.metadata.labels` |
| `field is immutable: spec.selector` | Tried to change the selector | Create a new Deployment (or delete/recreate) |
| Rollout stuck at `1 out of N new replicas updated` | New Pods aren't Ready (bad image/probe/config/quota/resources) | `describe pod`, `logs`, `get events`; then `rollout undo` |
| `ProgressDeadlineExceeded` | Rollout didn't progress within the deadline | Fix the cause or roll back; consider a longer deadline for slow apps |
| Downtime during rolling updates | No readiness probe, `maxUnavailable` too high, no `preStop`/graceful shutdown, Service/ingress lag | Add readiness; `maxUnavailable: 0`; `preStop` sleep; check graceful shutdown |
| Rollout never starts after `apply` | Changed a non-template field (replicas, strategy, etc.) | Only template changes trigger rollouts; use `rollout restart` if needed |
| ConfigMap changed but Pods unchanged | Env vars/mounted files aren't refreshed for env; a rollout isn't triggered | `kubectl rollout restart` (or use a config hash annotation, Chapter 9/22) |
| Old ReplicaSets pile up | `revisionHistoryLimit` too high | Set to 3–10 |
| `apply` resets replica count set by HPA | `replicas:` in manifest fights the autoscaler | Remove `replicas` from the manifest when using an HPA |
| Rollback doesn't work (`no rollout history found`) | `revisionHistoryLimit: 0` or history pruned | Keep history; roll forward with the old image |
| Two Deployments steal each other's Pods | Overlapping selectors | Unique selectors (include a `track`/`version` label) |
| Pods stay `Pending` during a surge | Not enough cluster capacity for surge Pods | Lower `maxSurge`, add capacity, or tune requests |
| `rollout status` hangs forever in CI | No timeout | Use `--timeout` and check the exit code |
| Rollback re-applied bad config | Config and image were changed together | Roll back both; keep config changes versioned with the template |
| `Progressing=True` but some Pods restart (`CrashLoopBackOff`) after minutes | Pod Ready then crashes; `minReadySeconds` too low | Set `minReadySeconds`; fix the app |

---

## 6.13 Exercises

### Exercise 1 — Concept check
1. What are the three essential parts of a ReplicaSet spec?
2. Why does deleting a Pod owned by a ReplicaSet not permanently remove it?
3. Which fields of a Deployment trigger a new rollout, and which don't?
4. What is the `pod-template-hash` label for?
5. What is the relationship between `maxSurge`, `maxUnavailable`, and total/available Pods during an update?
6. What does `kubectl rollout undo` actually change?
7. Why doesn't Kubernetes automatically roll back a failed rollout, and how can you detect it?
8. Why must you avoid overlapping selectors?

### Exercise 2 — Rolling update math
A Deployment has `replicas: 10`, `maxSurge: 30%`, `maxUnavailable: 20%`.
(a) Compute the absolute values (including rounding direction). (b) What are the maximum total Pods and minimum available Pods during the update? (c) What would `maxSurge: 0, maxUnavailable: 0` do?

### Exercise 3 — Write a Deployment
Write a Deployment `api` with: 3 replicas, image `hashicorp/http-echo:1.0` with args `-text=api-v1`, a readiness probe on port 5678, `maxUnavailable: 0`/`maxSurge: 1`, `minReadySeconds: 10`, `revisionHistoryLimit: 3`, memory request/limit of `32Mi`/`64Mi`. Expose it with a Service on port 80. Then update it to `-text=api-v2` and confirm from a client Pod that responses switch over with **no failed requests** during the rollout.

### Exercise 4 — Break and diagnose (three failures)
Create three Deployments that each fail to roll out for a *different* reason, and for each show the exact command/output that reveals the cause:
(a) bad image tag; (b) readiness probe hitting the wrong port; (c) a request of `cpu: 100` (cores). Then fix each using only `kubectl` (no YAML edits) where possible.

### Exercise 5 — History and rollback
Deploy `nginx:1.25`, upgrade to `1.26`, then `1.27`, then a broken `nginx:nope`. Annotate each revision with a change cause. List history; roll back to the `1.25` revision; then explain the revision numbers that result.

### Exercise 6 — Pause for a batch update
Using pause/resume, apply **three** changes (image, env var, resource request) as **one** rollout. Prove it by comparing `rollout history` before and after and by counting new ReplicaSets.

### Exercise 7 — Blue/green
Create `app-blue` (text `blue`) and `app-green` (text `green`) Deployments (3 replicas each) and a Service `app` currently selecting blue. Write the commands to (a) verify green privately (use a temporary Service or `port-forward`), (b) cut over to green, (c) roll back instantly. Explain the risks of this pattern for databases.

### Exercise 8 — Autoscaler-friendly manifest
Your team applies `deployment.yaml` from Git on every merge, and an HPA also scales the Deployment. Users complain that replica counts "reset" after each deploy. Explain the cause and fix it (show the YAML change). What happens to the Deployment's replica count when the field is omitted on first creation?

### Exercise 9 — Graceful updates
Write the Pod template changes (probe, `preStop`, grace period, `SIGTERM`-handling advice) required so a rolling update of a web app behind a Service drops **zero** requests. Explain the race condition the `preStop` sleep addresses.

### Exercise 10 — Challenge: A rollout script
Write `deploy.sh <deployment> <image>` that: records the current revision, sets the new image, annotates the change cause with a timestamp, waits up to 120s for the rollout, and **automatically rolls back and exits non-zero** if it fails, printing the reason from the Deployment's conditions and the last events of the failing Pod.

---

## 6.14 Exercise Solutions

<details>
<summary><strong>Solution 1 — Concept check</strong></summary>

1. `replicas`, `selector`, `template`.
2. The ReplicaSet sees actual < desired and creates a replacement Pod.
3. Only changes to `.spec.template` (image, env, resources, probes, template labels/annotations…) trigger a rollout. Scaling (`replicas`), strategy, `minReadySeconds`, `revisionHistoryLimit`, and the Deployment's own metadata do not.
4. It's added (by the Deployment controller) to a ReplicaSet's selector and Pods so that each template revision's Pods are distinct and ReplicaSets don't adopt each other's Pods.
5. Total Pods ≤ `replicas + maxSurge`; available Pods ≥ `replicas − maxUnavailable`.
6. It sets the Deployment's template back to that of an older ReplicaSet (creating a new revision number for it); the normal rolling strategy then swaps ReplicaSets.
7. A failure might be transient or be due to external causes; automatic rollback could also hide problems. Detect via `progressDeadlineSeconds` → `ProgressDeadlineExceeded`, and `kubectl rollout status` returning non-zero.
8. Controllers would adopt and delete each other's Pods, causing flapping, and Services/HPAs may target unintended Pods.
</details>

<details>
<summary><strong>Solution 2 — Rolling update math</strong></summary>

(a) `maxSurge = 30% × 10 = 3` (round up → 3). `maxUnavailable = 20% × 10 = 2` (round down → 2).
(b) Max total Pods = 10 + 3 = **13**; min available Pods = 10 − 2 = **8**.
(c) It is **invalid**; the API rejects both being zero because no progress would be possible.
</details>

<details>
<summary><strong>Solution 3 — Write a Deployment</strong></summary>

```yaml
apiVersion: apps/v1
kind: Deployment
metadata: { name: api }
spec:
  replicas: 3
  revisionHistoryLimit: 3
  minReadySeconds: 10
  selector:
    matchLabels: { app: api }
  strategy:
    type: RollingUpdate
    rollingUpdate: { maxSurge: 1, maxUnavailable: 0 }
  template:
    metadata:
      labels: { app: api }
    spec:
      containers:
        - name: echo
          image: hashicorp/http-echo:1.0
          args: ["-text=api-v1"]
          ports: [{ containerPort: 5678 }]
          readinessProbe:
            tcpSocket: { port: 5678 }
            periodSeconds: 2
          resources:
            requests: { memory: 32Mi }
            limits: { memory: 64Mi }
---
apiVersion: v1
kind: Service
metadata: { name: api }
spec:
  selector: { app: api }
  ports: [{ port: 80, targetPort: 5678 }]
```
Test: run a looping client (as in Lab 6.11.3) and `kubectl set args`-style update via `kubectl patch deployment api --type=json -p '[{"op":"replace","path":"/spec/template/spec/containers/0/args/0","value":"-text=api-v2"}]'`. `kubectl logs <client> | sort | uniq -c` shows `api-v1` then `api-v2` with no empty/failed lines (use `-w "%{http_code}"` to confirm all 200).
</details>

<details>
<summary><strong>Solution 4 — Break and diagnose</strong></summary>

(a) `kubectl create deployment a --image=nginx:nope` → Pods `ErrImagePull`; `kubectl describe pod -l app=a` Events: `manifest unknown`. Fix: `kubectl set image deployment/a nginx=nginx:1.27`.
(b) Deployment with readiness `httpGet` on port 9999 → Pods `Running 0/1`; `describe pod`: `Readiness probe failed: ... connection refused`; `rollout status` stalls. Fix: `kubectl patch deployment b --type=json -p '[{"op":"replace","path":"/spec/template/spec/containers/0/readinessProbe/httpGet/port","value":80}]'`.
(c) `kubectl create deployment c --image=nginx:1.27` then `kubectl set resources deployment c --requests=cpu=100` → new Pod `Pending`; `describe pod`: `FailedScheduling: 0/3 nodes ... Insufficient cpu`. Fix: `kubectl set resources deployment c --requests=cpu=100m`.
</details>

<details>
<summary><strong>Solution 5 — History and rollback</strong></summary>

```bash
kubectl create deployment h --image=nginx:1.25
kubectl annotate deploy/h kubernetes.io/change-cause="initial 1.25"
kubectl set image deploy/h nginx=nginx:1.26 && kubectl annotate deploy/h kubernetes.io/change-cause="upgrade 1.26" --overwrite
kubectl set image deploy/h nginx=nginx:1.27 && kubectl annotate deploy/h kubernetes.io/change-cause="upgrade 1.27" --overwrite
kubectl set image deploy/h nginx=nginx:nope  && kubectl annotate deploy/h kubernetes.io/change-cause="BAD" --overwrite
kubectl rollout history deploy/h
kubectl rollout undo deploy/h --to-revision=1
kubectl rollout history deploy/h
```
Note: annotating the Deployment metadata after `set image` labels the *current* revision. Result: revisions 2, 3, 4 (bad), and **5** (the rolled-back 1.25). Revision 1 disappears because its ReplicaSet was reused and renumbered to 5.
</details>

<details>
<summary><strong>Solution 6 — Pause for a batch update</strong></summary>

```bash
kubectl rollout history deploy/web | tail -2         # note last revision N
kubectl rollout pause deploy/web
kubectl set image deploy/web nginx=nginx:1.27
kubectl set env deploy/web FOO=bar
kubectl set resources deploy/web --requests=cpu=40m
kubectl get rs -l app=web                            # no new RS yet
kubectl rollout resume deploy/web
kubectl rollout history deploy/web | tail -2         # revision N+1 only
kubectl get rs -l app=web                            # exactly one new RS
```
</details>

<details>
<summary><strong>Solution 7 — Blue/green</strong></summary>

```bash
# Deployments app-blue / app-green with labels {app: app, color: blue|green}; Service selects color=blue
# (a) private verification
kubectl port-forward deploy/app-green 8081:5678 &     # or a second Service "app-green-preview" selecting color=green
curl localhost:8081; kill %1
# (b) cutover
kubectl patch service app -p '{"spec":{"selector":{"app":"app","color":"green"}}}'
# (c) instant rollback
kubectl patch service app -p '{"spec":{"selector":{"app":"app","color":"blue"}}}'
```
Database risk: both versions share the same data store, so schema changes must be backward compatible (expand → migrate → contract); otherwise a rollback to blue may break against new-schema data. Also, double the capacity is needed during the switch.
</details>

<details>
<summary><strong>Solution 8 — Autoscaler-friendly manifest</strong></summary>

Cause: `replicas: N` in the manifest is reapplied on each `apply`, resetting the count the HPA chose. Fix: **remove `spec.replicas` from the manifest** (the HPA owns it). If omitted at first creation, `replicas` defaults to **1**; the HPA scales from there, and later applies don't touch the field (client-side apply only manages fields present in last-applied; with server-side apply the HPA/`scale` subresource manager retains ownership).

```yaml
spec:
  # replicas: 3   ← delete this line when an HPA manages scaling
  selector: ...
```
Also set `minReplicas` in the HPA to the baseline you want.
</details>

<details>
<summary><strong>Solution 9 — Graceful updates</strong></summary>

```yaml
spec:
  minReadySeconds: 5
  template:
    spec:
      terminationGracePeriodSeconds: 45
      containers:
        - name: app
          readinessProbe: { httpGet: { path: /ready, port: 8080 }, periodSeconds: 2, failureThreshold: 2 }
          lifecycle:
            preStop: { exec: { command: ["sh","-c","sleep 8"] } }
          # App must trap SIGTERM, stop accepting new connections, finish in-flight requests, exit 0;
          # run it as PID 1 via exec form (or tini).
```
Plus `maxUnavailable: 0`. **Race:** when a Pod is deleted, endpoint removal and `SIGTERM` happen in parallel, and propagation to kube-proxy/ingress takes a moment. Without a `preStop` sleep the app may start shutting down while some clients are still being routed to it, causing connection errors. The sleep delays `SIGTERM` until traffic has drained away.
</details>

<details>
<summary><strong>Solution 10 — A rollout script</strong></summary>

```bash
#!/usr/bin/env bash
set -uo pipefail
D="${1:?deployment}"; IMG="${2:?image}"
C=$(kubectl get deploy "$D" -o jsonpath='{.spec.template.spec.containers[0].name}')
PREV=$(kubectl get deploy "$D" -o jsonpath='{.spec.template.spec.containers[0].image}')
echo "Deploying $IMG (previous: $PREV)"

kubectl set image "deployment/$D" "$C=$IMG"
kubectl annotate "deployment/$D" kubernetes.io/change-cause="deploy $IMG at $(date -u +%FT%TZ)" --overwrite

if kubectl rollout status "deployment/$D" --timeout=120s; then
  echo "Rollout OK"; exit 0
fi

echo "Rollout FAILED. Conditions:" >&2
kubectl get deploy "$D" -o jsonpath='{range .status.conditions[*]}{.type}={.status} {.reason}: {.message}{"\n"}{end}' >&2
SEL=$(kubectl get deploy "$D" -o jsonpath='{.spec.selector.matchLabels}' | sed 's/[{}"]//g; s/:/=/g')
BADPOD=$(kubectl get pods -l "$SEL" --sort-by=.metadata.creationTimestamp -o name | tail -1)
echo "Events for $BADPOD:" >&2
kubectl get events --field-selector involvedObject.name="${BADPOD#pod/}" --sort-by=.lastTimestamp | tail -5 >&2

kubectl rollout undo "deployment/$D"
kubectl rollout status "deployment/$D" --timeout=120s
exit 1
```
(The selector conversion is a simplification that works for a single-label `matchLabels`.)
</details>

---

## 6.15 Quick Reference Cheat Sheet

```yaml
# ---------- Deployment skeleton ----------
apiVersion: apps/v1
kind: Deployment
metadata: { name: NAME, labels: { app: NAME } }
spec:
  replicas: 3                          # omit if an HPA manages scaling
  revisionHistoryLimit: 5
  progressDeadlineSeconds: 600
  minReadySeconds: 5
  selector: { matchLabels: { app: NAME } }          # immutable
  strategy:
    type: RollingUpdate                # or Recreate
    rollingUpdate: { maxSurge: 25%, maxUnavailable: 0 }
  template:
    metadata: { labels: { app: NAME } }              # must satisfy selector
    spec:
      containers:
        - name: app
          image: IMG:TAG
          readinessProbe: { httpGet: { path: /ready, port: 8080 } }
```

```bash
# ---------- Commands ----------
kubectl create deployment NAME --image=IMG --replicas=N [--dry-run=client -o yaml]
kubectl set image deploy/NAME CONTAINER=IMG:TAG
kubectl scale deploy NAME --replicas=N
kubectl rollout status  deploy/NAME [--timeout=120s]
kubectl rollout history deploy/NAME [--revision=N]
kubectl rollout undo    deploy/NAME [--to-revision=N]
kubectl rollout pause|resume|restart deploy/NAME
kubectl annotate deploy/NAME kubernetes.io/change-cause="why" --overwrite
kubectl get deploy,rs,pods -l app=NAME
kubectl get rs -l app=NAME -w
kubectl delete rs NAME --cascade=orphan
kubectl get deploy NAME -o jsonpath='{range .status.conditions[*]}{.type}={.status} {.reason}{"\n"}{end}'
```

**Rolling update math:** `total ≤ replicas + maxSurge` · `available ≥ replicas − maxUnavailable` · surge rounds **up**, unavailable rounds **down** · both can't be 0.

---

## 6.16 Chapter Summary

- **Controllers** implement desired state: a **ReplicaSet** keeps N Pods matching a selector alive (it adopts matching Pods, releases relabeled ones, and does not update existing Pods).
- A **Deployment** manages ReplicaSets, giving **rolling updates, rollbacks, history, scaling, and pause/resume**. Only changes to the **Pod template** create a new revision (new ReplicaSet with a unique `pod-template-hash`).
- **RollingUpdate** is governed by `maxSurge`/`maxUnavailable` (and `minReadySeconds`); **Recreate** trades downtime for never mixing versions. **Readiness probes** make rolling updates safe.
- Failed rollouts **stall (not roll back)**; detect with `progressDeadlineSeconds`/`rollout status` and recover with `rollout undo`.
- `kubectl rollout` (`status`, `history`, `undo`, `pause`, `resume`, `restart`) is your control panel; record **change causes**; in GitOps, roll back in Git.
- Keep selectors **unique and stable**. Never overlap them; use extra labels for canary and blue/green with plain Deployments and a Service.
- Let HPAs own `replicas`; avoid mixing imperative and declarative changes.

---

## 6.17 Self-Assessment Quiz

**1.** You change only `spec.replicas` from 3 to 5 on a Deployment. What happens?
A) New rollout and ReplicaSet  B) Existing ReplicaSet scales; no new revision  C) Pods are recreated  D) Error

**2.** With `replicas: 8`, `maxSurge: 25%`, `maxUnavailable: 25%`, what are the surge and unavailable values?
A) 2 and 2  B) 3 and 1  C) 2 and 1  D) 1 and 2

**3.** A rollout with a bad image is running with `maxUnavailable: 0`. What are users experiencing?

**4.** After `rollout undo` from revision 3, what is the new revision number?
A) 2  B) 3  C) 4  D) 1

**5.** How do you make three template edits produce a single rollout?

**6.** Can you change `spec.selector` of an existing Deployment (apps/v1)?

**7.** What flips the Deployment's `Progressing` condition to `False`?

**8.** Which strategy guarantees old and new Pods never run together?

**9.** Why is `kubectl rollout restart` useful after changing a ConfigMap consumed as env vars?

**10.** Two Deployments both select `app: web`. What can go wrong?

<details>
<summary><strong>Answers</strong></summary>

1. **B**.
2. **A**: surge = 2 (round up of 2), unavailable = 2 (2).
3. Nothing bad: the old Pods keep serving; the rollout just stalls (until you fix or undo it).
4. **C** (the rolled-back template is recorded as a new revision, 4).
5. `kubectl rollout pause`, make the edits, then `kubectl rollout resume`.
6. **No**: it's immutable in `apps/v1`.
7. No progress within `progressDeadlineSeconds` (`ProgressDeadlineExceeded`).
8. **Recreate**.
9. Environment variables are read at container start; a rolling restart creates new Pods that pick up the new values.
10. They adopt/delete each other's Pods (tug of war), and a Service selecting `app: web` would mix both sets.
</details>

---

## 6.18 Further Reading

- Deployments: <https://kubernetes.io/docs/concepts/workloads/controllers/deployment/>
- ReplicaSet: <https://kubernetes.io/docs/concepts/workloads/controllers/replicaset/>
- Performing a Rolling Update: <https://kubernetes.io/docs/tutorials/kubernetes-basics/update/update-intro/>
- Owners and Dependents (garbage collection): <https://kubernetes.io/docs/concepts/overview/working-with-objects/owners-dependents/>
- Deployment strategies (overview): <https://kubernetes.io/docs/concepts/workloads/controllers/deployment/#strategy>
- Progressive delivery with Argo Rollouts (preview of Chapter 24): <https://argo-rollouts.readthedocs.io/>

---

## Cleanup Checklist (before Chapter 7)

- [ ] Namespace `ch06` deleted; context namespace back to `default`
- [ ] `kubectl get pods -A` shows only system Pods
- [ ] You can explain how a Deployment, ReplicaSet, and Pod relate, and predict rolling-update counts
- [ ] Manifests saved in `~/k8s-course/ch06/`

**Next up → Chapter 7: Services and Networking Basics**
