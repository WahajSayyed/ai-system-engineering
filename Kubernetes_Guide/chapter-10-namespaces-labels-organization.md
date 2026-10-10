# Chapter 10: Namespaces, Labels, Annotations, and Organization

> **Part 2 — Core Workloads** | Estimated time: 7–9 hours | Level: Intermediate

## What you will learn

By the end of this chapter you will be able to:

- Explain what **namespaces** scope (and what they don't), and choose a sensible namespace strategy
- Create, inspect, and delete namespaces, and **unstick** a namespace that hangs in `Terminating`
- Use **labels** and **selectors** (equality-based and set-based) fluently, in `kubectl` and in manifests, and apply the recommended label conventions
- Use **annotations** appropriately, and know the difference between labels and annotations
- Understand **ownerReferences**, **finalizers**, and **cascading deletion**
- Govern per-namespace resources with **ResourceQuota** and **LimitRange**, and predict how admission responds
- Combine namespaces with **RBAC**, **Pod Security Admission**, and **NetworkPolicy** into a repeatable "namespace as a service" template
- Design basic multi-tenancy, naming, ownership, and cost-allocation conventions

## Prerequisites

- Chapters 1–9 completed
- The `kind-dev` cluster running (3 nodes)
- Basic RBAC awareness (Chapter 17 goes deeper; we use just enough here)

---

## 10.1 Why Organization Matters

A single cluster typically hosts many applications, teams, and environments. Without structure you get name collisions, "who owns this?" mysteries, noisy-neighbor outages, unreviewable permissions, and surprise cloud bills.

Kubernetes gives you four organizing tools. Each does a different job:

| Tool | Answers the question | Enforced by the platform? |
|---|---|---|
| **Namespace** | *Where* does this live? Who may touch it? How much may it use? | Yes: scoping, RBAC, quotas, policies |
| **Label** | *What kind of thing* is this? (queryable) | Used by selectors (Services, Deployments, policies, `kubectl`) |
| **Annotation** | *What else should tools or humans know?* (not queryable) | Not for selection; consumed by tools |
| **Owner reference / finalizer** | *What created this?* / *What must happen before deletion?* | Yes: garbage collection and deletion flow |

---

## 10.2 Namespaces

A **namespace** is a virtual partition of a cluster. Object names must be unique **within** a namespace (per kind), but the same name can exist in different namespaces.

### 10.2.1 What namespaces scope

| Scoped by namespace | Notes |
|---|---|
| **Names** | `web` in `team-a` ≠ `web` in `team-b` |
| **RBAC** | Roles/RoleBindings are namespaced; grant a team control of only their namespace |
| **Resource quotas and limit ranges** | Per-namespace budgets and defaults |
| **Policies** | NetworkPolicy, Pod Security Admission labels, Kyverno/Gatekeeper rules can differ by namespace |
| **Secrets, ConfigMaps, ServiceAccounts, PVCs** | A Pod can only reference these **in its own namespace** |
| **DNS** | Service names resolve as `<svc>.<namespace>.svc.cluster.local` |
| **Most workload objects** | Pods, Deployments, Services, Jobs, Ingresses… |

### 10.2.2 What namespaces do **not** do

| Misconception | Reality |
|---|---|
| "Namespaces isolate network traffic" | **No.** By default every Pod can reach every other Pod in the cluster. You need **NetworkPolicy** (Chapter 18) and a CNI that enforces it |
| "Namespaces are a security boundary" | Only in combination with RBAC, quotas, Pod Security, NetworkPolicy, and careful node/runtime sharing. A container escape or a cluster-admin mistake crosses namespaces |
| "Namespaces partition nodes" | **No.** Pods from all namespaces share nodes (use taints/affinity/node pools if you need dedicated nodes) |
| "Everything is namespaced" | Some objects are **cluster-scoped**: Nodes, PersistentVolumes, StorageClasses, Namespaces, ClusterRoles/Bindings, CRDs, IngressClasses, GatewayClasses |

```bash
kubectl api-resources --namespaced=true  | head      # namespaced kinds
kubectl api-resources --namespaced=false | head      # cluster-scoped kinds
```

### 10.2.3 Built-in namespaces

| Namespace | Purpose |
|---|---|
| `default` | Where objects land if you don't specify. **Avoid using it for real workloads** |
| `kube-system` | Control plane add-ons and system components (CoreDNS, kube-proxy, …) |
| `kube-public` | Publicly readable data (rarely used) |
| `kube-node-lease` | Node heartbeat Lease objects |

Every namespace automatically gets the immutable label **`kubernetes.io/metadata.name=<name>`**, which is what NetworkPolicies and Gateway `allowedRoutes` selectors commonly use to target a namespace by name.

### 10.2.4 Working with namespaces

```bash
kubectl create namespace team-a
kubectl get namespaces --show-labels
kubectl get pods -n team-a                       # one namespace
kubectl get pods -A                              # all namespaces
kubectl config set-context --current --namespace=team-a      # default namespace for this context
kubectl describe namespace team-a                # shows labels, quotas, limit ranges
kubectl delete namespace team-a                  # deletes EVERYTHING inside it!
```

In manifests: set `metadata.namespace`. If it conflicts with `-n`, `kubectl` errors, which is a useful safety net.

```yaml
apiVersion: v1
kind: Namespace
metadata:
  name: team-a
  labels:
    team: platform
    env: dev
  annotations:
    owner: "platform-team@example.com"
```

**Naming rules:** a DNS label: lowercase alphanumerics and `-`, ≤ 63 characters. Don't use the `kube-` prefix (reserved).

### 10.2.5 Cross-namespace communication

Pods can call Services in other namespaces via DNS (`web.team-b` or `web.team-b.svc.cluster.local`). There's no built-in wall: you add one with NetworkPolicy.

### 10.2.6 Namespace deletion: how it works, and why it hangs

Deleting a namespace sets it to **Terminating** and the **namespace controller** deletes every object in it. It then removes the `kubernetes` finalizer from the Namespace and the object disappears. If it stays `Terminating`, something blocked it:

| Cause | How to see it |
|---|---|
| An object with a **finalizer** that no controller is clearing (controller uninstalled, CRD removed, external dependency) | `kubectl get ns X -o yaml` → `status.conditions` (`NamespaceContentRemaining`, `NamespaceFinalizersRemaining`) |
| **Aggregated API/webhook down** (e.g., metrics-server APIService unavailable) so discovery fails | Condition `NamespaceDeletionDiscoveryFailure` |
| A **CRD** was deleted before its custom resources (can't list/delete them) | `NamespaceDeletionContentFailure` |
| A blocking **admission webhook** rejects deletions | Events / API server logs |
| A Pod stuck `Terminating` (node down, volume detach problems) | `kubectl get pods -n X` |

**Fix, in order of preference:** (1) find what remains: `kubectl api-resources --verbs=list --namespaced -o name | xargs -n1 kubectl get --show-kind --ignore-not-found -n X`; (2) restore the missing controller/CRD/webhook so it can clean up; (3) as a last resort, remove the stuck object's finalizers (`kubectl patch ... -p '{"metadata":{"finalizers":null}}' --type=merge`). Forcing the namespace's own `finalize` subresource is a last-last resort that can leave orphaned external resources.

### 10.2.7 Namespace strategies

| Strategy | Example | Pros | Cons |
|---|---|---|---|
| **Per team** | `team-payments`, `team-search` | Clear ownership; RBAC and quotas map to org chart | Environments mixed unless clusters are separate |
| **Per environment** | `dev`, `staging`, `prod` (in one cluster) | Simple for small orgs | Weak isolation between environments; prod should normally be a **separate cluster** |
| **Per app (or per app+env)** | `shop-prod`, `shop-staging` | Fine-grained control and cleanup | Many namespaces to manage |
| **Per tenant/customer** | `tenant-acme` | Strong separation for SaaS | Automation required; scaling limits at very large counts |
| **Per developer/PR (ephemeral)** | `pr-1234` | Safe previews, easy cleanup | Needs TTL/cleanup automation, quotas |

**Guidelines**

- **Separate clusters for production vs non-production** where you can; namespaces are not a strong enough barrier for prod vs dev
- Prefer **fewer, well-governed namespaces** over hundreds of hand-made ones; automate creation with a template (Section 10.8)
- Never deploy real workloads to `default` or `kube-system`
- Use consistent names: `<team>-<env>` or `<app>-<env>`, lowercase, no personal names
- Hierarchical namespace tooling (e.g., HNC) exists for parent/child policy inheritance, but check its maintenance status before adopting it

---

## 10.3 Labels

**Labels** are key/value pairs on objects used to **identify, group, and select**. They're the glue of Kubernetes: Services find Pods, Deployments find ReplicaSets, NetworkPolicies find Pods, schedulers find nodes, humans find everything else.

### 10.3.1 Syntax rules

```
key:    [prefix/]name
          prefix: optional DNS subdomain (≤253 chars), e.g. example.com/
          name:   ≤63 chars; alphanumerics, '-', '_', '.'; must start and end alphanumeric
value:  ≤63 chars; same character rules; may be empty
```

- The prefixes `kubernetes.io/` and `k8s.io/` are **reserved** for core components
- Values are always **strings** (quote numbers and booleans in YAML!)

### 10.3.2 Recommended labels (`app.kubernetes.io/*`)

A shared vocabulary so tools (dashboards, Helm, cost tools) understand your objects:

| Label | Meaning | Example |
|---|---|---|
| `app.kubernetes.io/name` | Application name | `mysql` |
| `app.kubernetes.io/instance` | Unique instance of the app | `mysql-prod` |
| `app.kubernetes.io/version` | Current version | `8.0.36` |
| `app.kubernetes.io/component` | Role within the architecture | `database` |
| `app.kubernetes.io/part-of` | Higher-level application this belongs to | `shop` |
| `app.kubernetes.io/managed-by` | Tool managing it | `helm`, `argocd` |

**Organizational labels** worth standardizing (yours to define, ideally with a company prefix such as `example.com/`):

| Label | Use |
|---|---|
| `team` / `example.com/team` | Ownership, alert routing, access reviews |
| `env` | `dev`, `staging`, `prod` |
| `tier` | `frontend`, `backend`, `data` |
| `cost-center` / `example.com/cost-center` | Cost allocation (Chapter 34) |
| `example.com/data-classification` | Security policy selection |

### 10.3.3 Labels on nodes and well-known labels

| Label | Meaning |
|---|---|
| `kubernetes.io/hostname` | Node name |
| `kubernetes.io/os`, `kubernetes.io/arch` | `linux`/`windows`, `amd64`/`arm64` |
| `topology.kubernetes.io/region`, `topology.kubernetes.io/zone` | Failure domains |
| `node.kubernetes.io/instance-type` | Cloud instance type |
| `node-role.kubernetes.io/control-plane` | Control plane nodes |

```bash
kubectl get nodes --show-labels
kubectl get nodes -L kubernetes.io/arch,topology.kubernetes.io/zone
```

### 10.3.4 Selectors

**Equality-based**

```bash
kubectl get pods -l app=web
kubectl get pods -l app=web,env=prod          # AND
kubectl get pods -l 'env!=prod'
```

**Set-based**

```bash
kubectl get pods -l 'env in (staging,prod)'
kubectl get pods -l 'tier notin (data)'
kubectl get pods -l team                      # label exists
kubectl get pods -l '!team'                   # label does not exist
```

**In manifests:**

```yaml
selector:
  matchLabels:                  # equality (all must match)
    app: web
  matchExpressions:             # set-based
    - { key: env,  operator: In,           values: [staging, prod] }
    - { key: tier, operator: NotIn,        values: [data] }
    - { key: team, operator: Exists }
    - { key: legacy, operator: DoesNotExist }
```

`matchLabels` and `matchExpressions` are **ANDed**. (Services use the simpler equality-only `selector:` map.)

**Where selectors appear:** Service → Pods; Deployment/ReplicaSet/StatefulSet/DaemonSet/Job → Pods; NetworkPolicy; PodDisruptionBudget; affinity/anti-affinity and topology spread constraints; ResourceQuota `scopeSelector`; HPA targets (via the workload); Gateway `allowedRoutes` namespace selectors; Prometheus ServiceMonitor; `kubectl -l`.

### 10.3.5 Operating on labels

```bash
kubectl label pod web-1 env=prod                    # add
kubectl label pod web-1 env=staging --overwrite     # change
kubectl label pod web-1 env-                        # remove
kubectl label pods -l app=web tier=frontend         # bulk
kubectl label namespace team-a team=payments
kubectl get pods -L app,env,tier                    # show label values as columns
kubectl get pods --show-labels
kubectl delete pods -l env=dev                      # bulk delete by label
```

### 10.3.6 Label hygiene and pitfalls

| Pitfall | Advice |
|---|---|
| **Selector immutability:** a Deployment's `spec.selector` can't change | Choose stable, minimal selector labels (usually `app.kubernetes.io/name` + `instance`) |
| Putting **version** in the selector | Version belongs in a *non-selector* label |
| **Overlapping selectors** between controllers | They fight over Pods (Chapter 6) |
| Labels on the **Deployment** don't reach its **Pods** | Pod labels come from `spec.template.metadata.labels` |
| **Typos** (`env=prd` vs `prod`) | Standardize and **enforce with policy** (Kyverno/Gatekeeper, Chapter 19) |
| **High-cardinality** label values (user IDs, request IDs) | Labels end up in metrics (Prometheus); unbounded values explode storage |
| Sensitive data in labels | Labels are visible to anyone who can read the object |
| Changing labels on **running** Pods | Can detach them from Services/controllers (useful for quarantine; dangerous by accident) |

---

## 10.4 Annotations

**Annotations** attach **non-identifying metadata**. They're **not** used by selectors and can hold larger, richer values than labels.

| | Labels | Annotations |
|---|---|---|
| Purpose | Identify and select | Describe; configure tools |
| Selectable | ✅ | ❌ |
| Value size | ≤ 63 chars | Large (total annotations per object ≤ **256 KiB**) |
| Typical content | `app=web`, `env=prod` | Build info, contacts, tool settings, JSON blobs |

**Common uses**

```yaml
metadata:
  annotations:
    # Humans
    example.com/owner: "payments-team@example.com"
    example.com/runbook: "https://wiki.example.com/runbooks/payments"
    example.com/description: "Handles card authorization requests"
    # Build/deploy provenance
    example.com/git-sha: "9f2c1ab"
    kubernetes.io/change-cause: "bump nginx to 1.27"
    # Tool configuration (examples; keys vary by tool)
    prometheus.io/scrape: "true"                      # a convention used by some Prometheus setups
    cluster-autoscaler.kubernetes.io/safe-to-evict: "false"
    cert-manager.io/cluster-issuer: letsencrypt-prod
    # Added by Kubernetes tooling
    kubectl.kubernetes.io/last-applied-configuration: "{...}"
    deployment.kubernetes.io/revision: "3"
```

**Rules of thumb:** use **labels** when something must be **selected on**; use **annotations** for everything else. Never put secrets in annotations (they're readable and often logged). Prefix custom keys with your domain to avoid collisions.

```bash
kubectl annotate deployment web example.com/owner="payments-team" --overwrite
kubectl annotate deployment web example.com/owner-            # remove
kubectl get deployment web -o jsonpath='{.metadata.annotations}'
```

---

## 10.5 Owner References, Finalizers, and Cascading Deletion

### 10.5.1 ownerReferences

Controllers mark objects they create with `metadata.ownerReferences` (owner kind, name, UID):

```
Deployment web ──owns──► ReplicaSet web-7c5d… ──owns──► Pods
```

The **garbage collector** deletes dependents when their owner is deleted. Owners and dependents must be in the **same namespace** (cluster-scoped owners can own namespaced objects, but not the reverse).

```bash
kubectl get pod web-7c5d-abcde -o jsonpath='{.metadata.ownerReferences}{"\n"}'
```

### 10.5.2 Cascading deletion modes

| Mode | Command | Behavior |
|---|---|---|
| **Background** (default) | `kubectl delete deploy web` | Owner is removed immediately; the garbage collector deletes dependents afterward |
| **Foreground** | `kubectl delete deploy web --cascade=foreground` | Owner stays (with `foregroundDeletion` finalizer) until dependents are gone |
| **Orphan** | `kubectl delete deploy web --cascade=orphan` | Owner is deleted; dependents are **kept** (ownerless) |

### 10.5.3 Finalizers

A **finalizer** is a string in `metadata.finalizers` that tells Kubernetes **"don't actually delete this object until a controller says it's done cleaning up."** Deleting an object with finalizers sets `metadata.deletionTimestamp` and leaves it in place (Terminating). Each controller removes **its own** finalizer when its cleanup finishes; once the list is empty, the object is removed.

Examples: `kubernetes.io/pvc-protection` (blocks deleting a PVC in use by a Pod), `foregroundDeletion`, operators' custom finalizers that tear down cloud resources. A missing controller is the usual reason objects hang forever.

```bash
kubectl get <kind> <name> -o jsonpath='{.metadata.deletionTimestamp} {.metadata.finalizers}{"\n"}'
kubectl patch <kind> <name> --type=merge -p '{"metadata":{"finalizers":null}}'     # last resort: skips cleanup!
```

---

## 10.6 Governing Resources per Namespace

### 10.6.1 ResourceQuota

A **ResourceQuota** caps the **aggregate** resources and object counts in a namespace.

```yaml
apiVersion: v1
kind: ResourceQuota
metadata:
  name: team-quota
  namespace: team-a
spec:
  hard:
    # Compute (sum across all Pods in the namespace)
    requests.cpu: "4"
    requests.memory: 8Gi
    limits.cpu: "8"
    limits.memory: 16Gi
    # Storage
    requests.storage: 100Gi
    persistentvolumeclaims: "10"
    # fast-ssd.storageclass.storage.k8s.io/requests.storage: 50Gi
    # Object counts
    pods: "30"
    services: "10"
    services.loadbalancers: "1"
    services.nodeports: "0"
    secrets: "50"
    configmaps: "50"
    count/deployments.apps: "20"
    count/jobs.batch: "50"
```

**How it behaves**

- Enforced at **admission** time: a request that would push usage over the limit is rejected with `403 Forbidden: exceeded quota`
- Does **not** affect already-running objects; it prevents *new* objects (or scale-ups) from being created
- **If a namespace has a quota for `requests.cpu`/`limits.memory` etc., every new Pod must specify those values** (or get them from a LimitRange); otherwise it's rejected with `must specify limits.cpu...`
- For workloads (Deployments), the *ReplicaSet* fails to create Pods: you see `FailedCreate` events, not an error at `kubectl apply` time. A common surprise: the Deployment is "fine" but replicas are missing
- Usage is tracked in `status.used`; view with `kubectl describe quota -n team-a`
- Quotas count **requests/limits**, not actual usage

**Scopes** limit what a quota applies to: `Terminating`/`NotTerminating` (Pods with/without `activeDeadlineSeconds`, e.g., batch vs services), `BestEffort`/`NotBestEffort` (by QoS), and `PriorityClass` (via `scopeSelector`).

```yaml
spec:
  hard: { pods: "10" }
  scopeSelector:
    matchExpressions:
      - { scopeName: PriorityClass, operator: In, values: ["low"] }
```

### 10.6.2 LimitRange

A **LimitRange** sets **per-object** constraints and **defaults** within a namespace.

```yaml
apiVersion: v1
kind: LimitRange
metadata:
  name: defaults
  namespace: team-a
spec:
  limits:
    - type: Container
      defaultRequest: { cpu: 100m, memory: 64Mi }   # injected if the container sets no request
      default:        { cpu: 200m, memory: 128Mi }  # injected if the container sets no limit
      min:            { cpu: 50m,  memory: 32Mi }   # reject anything smaller
      max:            { cpu: "1",  memory: 512Mi }  # reject anything larger
      maxLimitRequestRatio: { cpu: "4" }            # limit may be at most 4x the request
    - type: Pod
      max: { cpu: "2", memory: 1Gi }                # sum of all containers in the Pod
    - type: PersistentVolumeClaim
      min: { storage: 1Gi }
      max: { storage: 50Gi }
```

- Applied at admission to **new** Pods/PVCs only (existing objects are unchanged)
- **Defaults make quotas usable:** developers don't have to specify requests/limits for every container, but the quota is still satisfied
- Violations are rejected with messages like `maximum cpu usage per Container is 1, but limit is 2`

### 10.6.3 Quota + LimitRange together

```
  Pod create ─► LimitRange: inject defaults, check min/max/ratio ─► ResourceQuota: check totals ─► allowed / 403
```

### 10.6.4 Other namespace-level guardrails (previews)

| Guardrail | What it does | Chapter |
|---|---|---|
| **Pod Security Admission** (namespace labels) | Enforce `privileged` / `baseline` / `restricted` Pod standards | 18 |
| **NetworkPolicy** (default-deny) | Restrict who can talk to whom | 18 |
| **RBAC** Role/RoleBinding | Who can do what in the namespace | 17 |
| **Policy engines** (Kyverno/Gatekeeper) | Enforce labels, registries, required fields | 19 |
| **PriorityClasses** | Which Pods win under pressure | 14, 16 |

**Pod Security labels** (set on the namespace):

```yaml
metadata:
  labels:
    pod-security.kubernetes.io/enforce: baseline        # reject violations
    pod-security.kubernetes.io/enforce-version: latest
    pod-security.kubernetes.io/warn: restricted         # warn on stricter violations
    pod-security.kubernetes.io/audit: restricted        # record in the audit log
```

---

## 10.7 Multi-Tenancy and Conventions

### 10.7.1 Soft vs hard multi-tenancy

| | Soft (trusted tenants, e.g. teams in one company) | Hard (untrusted tenants, e.g. SaaS customers) |
|---|---|---|
| Boundary | Namespace + RBAC + quota + NetworkPolicy + Pod Security | Separate clusters or strongly isolated node pools/sandboxed runtimes (gVisor/Kata), virtual clusters, strict policy |
| Risk tolerance | Mistakes, noisy neighbors | Malicious behavior, data exfiltration |

### 10.7.2 The "namespace as a service" template

Give every team the same baseline bundle, created by automation (GitOps, a platform CLI, or an operator):

| Component | Purpose |
|---|---|
| `Namespace` with standard labels/annotations (`team`, `env`, owner, cost center) | Identity and queries |
| `ResourceQuota` | Budget |
| `LimitRange` | Sensible defaults, guard against extremes |
| `RoleBinding`s (group → `edit`/`admin`; read-only for others) | Access control |
| Default-deny `NetworkPolicy` (+ allow DNS and necessary traffic) | Network isolation |
| Pod Security labels | Baseline hardening |
| (Optional) default `ServiceAccount` settings (`automountServiceAccountToken: false`) | Reduce token exposure |

### 10.7.3 Ownership and governance conventions

| Convention | Example |
|---|---|
| **Every namespace and workload has an owner** (annotation or label) | `team`, `example.com/owner` |
| **Standard labels required by policy** | Reject objects missing `team`/`app.kubernetes.io/name` |
| **Naming:** `<team>-<env>` for namespaces; `<app>` for workloads | `payments-prod` |
| **Cost allocation** by namespace and label | Tools like OpenCost (Chapter 34) |
| **Lifecycle:** TTL for ephemeral namespaces; `ttlSecondsAfterFinished` on Jobs; periodic cleanup of unlabeled/orphaned objects | Avoid zombie resources |
| **Don't use `default`** | Block via policy |
| **Document the contract** | What a namespace gets, how to request changes |

---

## 10.8 Hands-On Lab

> Uses `kind-dev`.

```bash
mkdir -p ~/k8s-course/ch10 && cd ~/k8s-course/ch10
kubectl config current-context        # kind-dev
```

### Lab 10.8.1 — Namespaces: scoping, DNS, and inventory

```bash
kubectl create namespace team-a
kubectl create namespace team-b
kubectl get namespaces --show-labels            # note the automatic kubernetes.io/metadata.name label

# The same name in two namespaces is fine
kubectl create deployment web --image=nginx:1.27 -n team-a
kubectl create deployment web --image=nginx:1.27 -n team-b
kubectl expose deployment web --port=80 -n team-a
kubectl get deploy -A | grep -E "NAMESPACE|web"
kubectl rollout status deployment/web -n team-a && kubectl rollout status deployment/web -n team-b

# Names are namespace-scoped (team-b has no Service "web")
kubectl run c -n team-b --rm -it --restart=Never --image=curlimages/curl -- curl -s -m 3 -o /dev/null -w "short name: %{http_code}\n" http://web || true
kubectl run c -n team-b --rm -it --restart=Never --image=curlimages/curl -- curl -s -m 3 -o /dev/null -w "cross-namespace: %{http_code}\n" http://web.team-a

# Which kinds are namespaced?
kubectl api-resources --namespaced=true -o name | head -15
kubectl api-resources --namespaced=false -o name | head -15

# Full inventory of one namespace (what "get all" misses)
kubectl api-resources --verbs=list --namespaced -o name \
  | xargs -n 1 kubectl get --show-kind --ignore-not-found -n team-a 2>/dev/null
```

Default namespace per context:

```bash
kubectl config set-context --current --namespace=team-a
kubectl get deploy                              # shows team-a's web
kubectl config set-context --current --namespace=default
```

### Lab 10.8.2 — A labeled fleet and selector practice

```bash
kubectl create namespace fleet
mk() {   # mk <name> <part-of> <tier> <env> <team>
cat <<EOF | kubectl apply -f - >/dev/null
apiVersion: apps/v1
kind: Deployment
metadata:
  name: $1
  namespace: fleet
  labels:
    app.kubernetes.io/name: $1
    app.kubernetes.io/part-of: $2
    tier: $3
    env: $4
    team: $5
spec:
  replicas: 1
  selector:
    matchLabels:
      app.kubernetes.io/name: $1
  template:
    metadata:
      labels:
        app.kubernetes.io/name: $1
        app.kubernetes.io/part-of: $2
        tier: $3
        env: $4
        team: $5
    spec:
      containers:
        - name: c
          image: nginx:1.27
          resources: { requests: { cpu: 10m, memory: 16Mi } }
EOF
}
mk cart-web   shop     frontend prod    payments
mk cart-api   shop     backend  prod    payments
mk cart-db    shop     data     prod    payments
mk search-api search   backend  staging search
mk search-ui  search   frontend staging search
mk scratch    sandbox  backend  dev     ""
kubectl get deploy -n fleet -L tier,env,team
```

**Query it:**

```bash
kubectl get deploy -n fleet -l env=prod
kubectl get deploy -n fleet -l 'env in (prod,staging),tier=backend'
kubectl get deploy -n fleet -l 'tier notin (data)'
kubectl get pods   -n fleet -l app.kubernetes.io/part-of=shop
kubectl get deploy -n fleet -l team                 # has a team label (even an empty value counts as "exists")
kubectl get deploy -n fleet -l '!team'              # no team label at all
kubectl get pods   -n fleet -l team=payments -o custom-columns=NAME:.metadata.name,TIER:.metadata.labels.tier,NODE:.spec.nodeName
kubectl get pods -A -l app.kubernetes.io/part-of     # across namespaces
kubectl get pods -n fleet --no-headers -L env | awk '{print $NF}' | sort | uniq -c    # count by label value
```

**Bulk operations:**

```bash
kubectl label pods -n fleet -l env=staging reviewed=true
kubectl get pods -n fleet -L reviewed
kubectl label pods -n fleet -l env=staging reviewed-
kubectl delete deployment -n fleet -l env=dev        # one command removes everything labeled dev
kubectl get deploy -n fleet
```

**Set-based selectors in a manifest:**

```bash
cat <<'EOF' | kubectl apply -f -
apiVersion: apps/v1
kind: Deployment
metadata: { name: expr-demo, namespace: fleet }
spec:
  replicas: 1
  selector:
    matchLabels: { app: expr-demo }
    matchExpressions:
      - { key: tier, operator: In, values: [backend, worker] }
  template:
    metadata:
      labels: { app: expr-demo, tier: backend }
    spec:
      containers: [{ name: c, image: nginx:1.27 }]
EOF
kubectl get deploy expr-demo -n fleet -o jsonpath='{.spec.selector}{"\n"}'
```

Now try a template whose `tier` label is `data` (not allowed by the selector): the API rejects it with `selector does not match template labels`.

### Lab 10.8.3 — Selector gotchas: labels on Deployments vs Pods, and quarantine

```bash
# Labels on the Deployment object are not the Pod labels
kubectl get deploy cart-web -n fleet --show-labels
kubectl get pods -n fleet -l app.kubernetes.io/name=cart-web --show-labels

# Quarantine a Pod: relabel it so the ReplicaSet replaces it, keep the original for inspection
POD=$(kubectl get pod -n fleet -l app.kubernetes.io/name=cart-web -o name | head -1)
kubectl label -n fleet $POD app.kubernetes.io/name=quarantined --overwrite
kubectl get pods -n fleet -L app.kubernetes.io/name | grep -E "cart-web|quarantined"
kubectl delete -n fleet $POD
```

### Lab 10.8.4 — Annotations

```bash
kubectl annotate deployment cart-web -n fleet \
  example.com/owner="payments-team@example.com" \
  example.com/runbook="https://wiki.example.com/runbooks/cart" \
  kubernetes.io/change-cause="initial deploy"
kubectl annotate deployment cart-web -n fleet example.com/build='{"sha":"9f2c1ab","pipeline":1842,"builtAt":"2026-10-02T10:00:00Z"}'

kubectl get deployment cart-web -n fleet -o jsonpath='{.metadata.annotations}' | tr ',' '\n'
kubectl get deployment cart-web -n fleet -o jsonpath='{.metadata.annotations.example\.com/build}'; echo
kubectl get deploy -n fleet -l 'example.com/owner' 2>&1 | head -3     # annotations are NOT selectable: no match
kubectl get deployment cart-web -n fleet -o yaml | grep -c last-applied    # 1 if created with apply
```

Annotations on the *Pod template* vs the Deployment: only template changes trigger rollouts (Chapter 6):

```bash
kubectl annotate deployment cart-web -n fleet example.com/note="no rollout" --overwrite
kubectl rollout history deployment/cart-web -n fleet                      # unchanged
kubectl patch deployment cart-web -n fleet -p '{"spec":{"template":{"metadata":{"annotations":{"example.com/note":"rollout!"}}}}}'
kubectl rollout history deployment/cart-web -n fleet                      # new revision
```

### Lab 10.8.5 — ResourceQuota in action

```bash
kubectl create namespace quota-demo
cat <<'EOF' | kubectl apply -f -
apiVersion: v1
kind: ResourceQuota
metadata: { name: team-quota, namespace: quota-demo }
spec:
  hard:
    requests.cpu: "1"
    requests.memory: 1Gi
    limits.cpu: "2"
    limits.memory: 2Gi
    pods: "5"
    count/deployments.apps: "2"
    configmaps: "5"
    services.loadbalancers: "0"
EOF
kubectl describe quota team-quota -n quota-demo

# 1. A Pod without resources is rejected (the quota demands requests/limits)
kubectl run nores --image=nginx:1.27 -n quota-demo
# Error: ... failed quota: team-quota: must specify limits.cpu for: nores; limits.memory ...; requests.cpu ...; requests.memory ...

# 2. With resources it works
cat <<'EOF' | kubectl apply -f -
apiVersion: v1
kind: Pod
metadata: { name: ok, namespace: quota-demo }
spec:
  containers:
    - name: c
      image: nginx:1.27
      resources:
        requests: { cpu: 250m, memory: 128Mi }
        limits:   { cpu: 500m, memory: 256Mi }
EOF
kubectl describe quota team-quota -n quota-demo | sed -n '/Resource/,$p'    # Used vs Hard

# 3. A Deployment that asks for too much: Deployment is accepted, but Pods are missing
cat <<'EOF' | kubectl apply -f -
apiVersion: apps/v1
kind: Deployment
metadata: { name: greedy, namespace: quota-demo }
spec:
  replicas: 5
  selector: { matchLabels: { app: greedy } }
  template:
    metadata: { labels: { app: greedy } }
    spec:
      containers:
        - name: c
          image: nginx:1.27
          resources:
            requests: { cpu: 250m, memory: 64Mi }
            limits:   { cpu: 250m, memory: 128Mi }
EOF
sleep 8
kubectl get deploy greedy -n quota-demo                        # READY 3/5 (1 CPU total minus 250m already used by "ok")
kubectl get rs -n quota-demo
kubectl describe rs -n quota-demo -l app=greedy | grep -A3 "FailedCreate" | head -8
# exceeded quota: team-quota, requested: requests.cpu=250m, used: requests.cpu=1, limited: requests.cpu=1

# 4. Object-count quotas
kubectl create deployment d2 --image=nginx:1.27 -n quota-demo       # count/deployments.apps: 2nd (greedy is the first) OK
kubectl create deployment d3 --image=nginx:1.27 -n quota-demo       # rejected: exceeded quota count/deployments.apps
kubectl create service loadbalancer lb --tcp=80:80 -n quota-demo    # rejected: services.loadbalancers=0
for i in 1 2 3 4 5 6; do kubectl create configmap cm$i --from-literal=a=b -n quota-demo 2>&1 | tail -1; done   # 6th fails: configmaps=5
kubectl describe quota team-quota -n quota-demo
```

Scale `greedy` down or delete the `ok` Pod and watch the ReplicaSet create the missing Pods once capacity frees up (`kubectl get pods -n quota-demo -w`).

### Lab 10.8.6 — LimitRange: defaults, min/max, ratio

```bash
cat <<'EOF' | kubectl apply -f -
apiVersion: v1
kind: LimitRange
metadata: { name: defaults, namespace: quota-demo }
spec:
  limits:
    - type: Container
      defaultRequest: { cpu: 100m, memory: 64Mi }
      default:        { cpu: 200m, memory: 128Mi }
      min:            { cpu: 50m,  memory: 32Mi }
      max:            { cpu: "1",  memory: 512Mi }
      maxLimitRequestRatio: { cpu: "4" }
    - type: PersistentVolumeClaim
      min: { storage: 1Gi }
      max: { storage: 10Gi }
EOF
kubectl describe limitrange defaults -n quota-demo

# Free some quota first
kubectl scale deployment greedy -n quota-demo --replicas=1
kubectl delete deployment d2 -n quota-demo

# 1. Pod WITHOUT resources now succeeds: defaults are injected, which satisfy the quota rule
kubectl run nores -n quota-demo --image=nginx:1.27
kubectl get pod nores -n quota-demo -o jsonpath='{.spec.containers[0].resources}{"\n"}'
# {"limits":{"cpu":"200m","memory":"128Mi"},"requests":{"cpu":"100m","memory":"64Mi"}}

# 2. Violations
kubectl run toobig -n quota-demo --image=nginx:1.27 --overrides='{"spec":{"containers":[{"name":"toobig","image":"nginx:1.27","resources":{"limits":{"cpu":"2","memory":"256Mi"},"requests":{"cpu":"500m","memory":"64Mi"}}}]}}'
# forbidden: maximum cpu usage per Container is 1, but limit is 2
kubectl run toosmall -n quota-demo --image=nginx:1.27 --overrides='{"spec":{"containers":[{"name":"toosmall","image":"nginx:1.27","resources":{"requests":{"cpu":"10m","memory":"64Mi"},"limits":{"cpu":"20m","memory":"64Mi"}}}]}}'
# forbidden: minimum cpu usage per Container is 50m, but request is 10m
kubectl run ratio -n quota-demo --image=nginx:1.27 --overrides='{"spec":{"containers":[{"name":"ratio","image":"nginx:1.27","resources":{"requests":{"cpu":"100m","memory":"64Mi"},"limits":{"cpu":"800m","memory":"128Mi"}}}]}}'
# forbidden: cpu max limit to request ratio per Container is 4, but provided ratio is 8.000000
```

**The LimitRange doesn't retroactively change existing Pods:** the `ok` Pod still has its own values, and `greedy`'s Pods are unchanged.

### Lab 10.8.7 — A reusable "namespace as a service" template

**`namespace-template.yaml`**

```yaml
apiVersion: v1
kind: Namespace
metadata:
  name: team-c
  labels:
    team: team-c
    env: dev
    pod-security.kubernetes.io/enforce: baseline
    pod-security.kubernetes.io/enforce-version: latest
    pod-security.kubernetes.io/warn: restricted
  annotations:
    example.com/owner: "team-c@example.com"
    example.com/cost-center: "cc-1234"
---
apiVersion: v1
kind: ResourceQuota
metadata: { name: standard-quota, namespace: team-c }
spec:
  hard:
    requests.cpu: "2"
    requests.memory: 4Gi
    limits.cpu: "4"
    limits.memory: 8Gi
    pods: "20"
    persistentvolumeclaims: "5"
    services.loadbalancers: "0"
    services.nodeports: "0"
---
apiVersion: v1
kind: LimitRange
metadata: { name: standard-limits, namespace: team-c }
spec:
  limits:
    - type: Container
      defaultRequest: { cpu: 100m, memory: 128Mi }
      default:        { cpu: 500m, memory: 256Mi }
      max:            { cpu: "1",  memory: 1Gi }
---
# Default-deny ingress (enforced only if your CNI supports NetworkPolicy; see Chapter 18)
apiVersion: networking.k8s.io/v1
kind: NetworkPolicy
metadata: { name: default-deny-ingress, namespace: team-c }
spec:
  podSelector: {}
  policyTypes: [Ingress]
---
# Team members get the built-in "edit" role in THIS namespace only
apiVersion: rbac.authorization.k8s.io/v1
kind: RoleBinding
metadata: { name: team-c-editors, namespace: team-c }
subjects:
  - { kind: User, name: alice, apiGroup: rbac.authorization.k8s.io }
roleRef:
  kind: ClusterRole
  name: edit
  apiGroup: rbac.authorization.k8s.io
```

```bash
kubectl apply -f namespace-template.yaml
kubectl describe namespace team-c                    # shows labels, quota usage, and limit ranges in one place
kubectl get quota,limitrange,networkpolicy,rolebinding -n team-c
```

Stamp out another team with one substitution:

```bash
sed 's/team-c/team-d/g' namespace-template.yaml | sed 's/alice/bob/' | kubectl apply -f -
kubectl get ns -l 'team in (team-c,team-d)'
```

(In production this is generated by GitOps overlays (Chapter 23), Helm, or a platform operator rather than `sed`.)

### Lab 10.8.8 — RBAC per namespace (impersonation)

```bash
kubectl auth can-i create deployments -n team-c --as=alice        # yes (edit role)
kubectl auth can-i create deployments -n team-a --as=alice        # no: no binding there
kubectl auth can-i get namespaces --as=alice                      # no: cluster-scoped
kubectl auth can-i delete resourcequota/standard-quota -n team-c --as=alice    # no: the edit role can't change quotas
kubectl auth can-i create rolebindings -n team-c --as=alice       # no: edit can't grant access

kubectl get pods -n team-c --as=alice                             # works (empty)
kubectl run mypod -n team-c --image=nginx:1.27 --as=alice         # works: LimitRange supplies defaults
kubectl get pods -n team-a --as=alice                             # Forbidden
kubectl get quota -n team-c --as=alice 2>&1 | head -2             # can view quota (edit includes read access)

kubectl delete pod mypod -n team-c --now
```

Teams can't remove their own guardrails: quota and limit ranges are owned by the platform, not the tenant.

### Lab 10.8.9 — Pod Security labels on a namespace

```bash
kubectl create namespace psa-demo
kubectl label namespace psa-demo \
  pod-security.kubernetes.io/enforce=restricted \
  pod-security.kubernetes.io/enforce-version=latest

# A typical default Pod violates "restricted"
kubectl run nginx --image=nginx:1.27 -n psa-demo
# Error: violates PodSecurity "restricted:latest": allowPrivilegeEscalation != false ..., unrestricted capabilities ...,
#        runAsNonRoot != true ..., seccompProfile ...

# A compliant Pod is accepted
cat <<'EOF' | kubectl apply -f -
apiVersion: v1
kind: Pod
metadata: { name: compliant, namespace: psa-demo }
spec:
  securityContext:
    runAsNonRoot: true
    runAsUser: 10001
    seccompProfile: { type: RuntimeDefault }
  containers:
    - name: app
      image: busybox:1.36
      command: ["sleep", "3600"]
      securityContext:
        allowPrivilegeEscalation: false
        capabilities: { drop: ["ALL"] }
EOF
kubectl get pod compliant -n psa-demo

# Warn mode: allowed, but you get a warning
kubectl label namespace psa-demo pod-security.kubernetes.io/enforce-
kubectl label namespace psa-demo pod-security.kubernetes.io/warn=restricted
kubectl run nginx2 --image=nginx:1.27 -n psa-demo          # created, with "Warning: would violate PodSecurity ..."
```

### Lab 10.8.10 — Rescue a namespace stuck in `Terminating`

```bash
kubectl create namespace stuck
cat <<'EOF' | kubectl apply -f -
apiVersion: v1
kind: ConfigMap
metadata:
  name: blocker
  namespace: stuck
  finalizers: ["example.com/block-deletion"]     # nobody will ever remove this
data: { k: v }
EOF
kubectl delete namespace stuck --wait=false
sleep 5
kubectl get namespace stuck                       # Terminating, and staying that way

# Diagnose
kubectl get namespace stuck -o jsonpath='{range .status.conditions[*]}{.type}={.status}  {.message}{"\n"}{end}'
kubectl -n stuck get cm blocker -o jsonpath='deletionTimestamp={.metadata.deletionTimestamp} finalizers={.metadata.finalizers}{"\n"}'
kubectl api-resources --verbs=list --namespaced -o name | xargs -n1 kubectl get --show-kind --ignore-not-found -n stuck 2>/dev/null

# Fix: clear the blocking finalizer (here we know it's safe; in real life, understand what cleanup you're skipping)
kubectl -n stuck patch cm blocker --type=merge -p '{"metadata":{"finalizers":null}}'
sleep 3
kubectl get namespace stuck                       # NotFound: gone
```

### Lab 10.8.11 — Ownership and cascading deletion

```bash
kubectl create namespace gc-demo
kubectl create deployment owner --image=nginx:1.27 --replicas=2 -n gc-demo
kubectl rollout status deployment/owner -n gc-demo
kubectl get rs,pods -n gc-demo -o custom-columns=KIND:.kind,NAME:.metadata.name,OWNER:.metadata.ownerReferences[0].name

# Orphan: delete only the owner chain's top
kubectl delete deployment owner -n gc-demo --cascade=orphan
kubectl get rs,pods -n gc-demo                     # ReplicaSet and Pods remain, ownerless
kubectl get rs -n gc-demo -o jsonpath='{.items[0].metadata.ownerReferences}{"\n"}'     # empty
kubectl delete rs --all -n gc-demo                 # deletes the RS (and its Pods) normally

# Foreground: owner waits for dependents
kubectl create deployment owner2 --image=nginx:1.27 --replicas=2 -n gc-demo
kubectl delete deployment owner2 -n gc-demo --cascade=foreground
kubectl get all -n gc-demo
```

### Lab 10.8.12 — Clean up

```bash
kubectl delete namespace team-a team-b team-c team-d fleet quota-demo psa-demo gc-demo
kubectl config set-context --current --namespace=default
```

---

## 10.9 Common Pitfalls and Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Resource "not found" but you just created it | Wrong namespace or context | `kubectl get <kind> -A \| grep name`; set `-n` or the context's namespace |
| `kubectl get all` looks empty/incomplete | `all` is a limited alias; wrong namespace | List kinds explicitly or use the inventory loop (Lab 10.8.1) |
| Namespace stuck `Terminating` | Finalizer with no controller; unavailable APIService; CRD removed first; stuck Pods | Inspect `status.conditions`; restore controller/CRD/APIService; as a last resort clear finalizers |
| Pod rejected: `must specify limits.cpu` | Quota demands requests/limits and no LimitRange defaults | Add resources or a LimitRange |
| Deployment shows fewer ready Pods than desired, no error at apply | ResourceQuota blocks the ReplicaSet | `kubectl describe rs` → `FailedCreate: exceeded quota`; raise quota or reduce requests |
| `exceeded quota: ... count/…` | Object-count quota reached | Clean up or raise the limit |
| Pod rejected: `maximum cpu usage per Container is …` | LimitRange max/min/ratio | Adjust requests/limits or the LimitRange |
| Existing Pods ignore a new LimitRange/quota | They're only enforced at admission for new objects | Recreate Pods (rollout) |
| Service selects nothing | Label mismatch; Pods in another namespace | `kubectl get pods --show-labels -n <ns>` |
| `selector does not match template labels` | Deployment selector not satisfied by the template | Fix labels or selector |
| `field is immutable: spec.selector` | Selectors are fixed after creation | Recreate the workload (choose stable labels up front) |
| Cross-namespace call fails with name error | Short name only resolves within the namespace | Use `svc.namespace` |
| Cross-namespace traffic unexpectedly allowed | No NetworkPolicy, or CNI doesn't enforce | Add default-deny policies; use an enforcing CNI (Chapter 18) |
| Pod rejected: `violates PodSecurity` | Namespace Pod Security enforcement | Fix securityContext or relax the namespace level deliberately |
| Labels changed and Pods vanished from a Service/ReplicaSet | Selector no longer matches (quarantine effect) | Restore the label or intended behavior |
| Annotation-based config ignored | Typo in the key; wrong object (Pod vs Deployment vs Ingress) | Check the tool's docs; put annotations on the object the tool reads |
| Metrics storage explodes | High-cardinality label values exported as metric labels | Keep label values bounded |
| Orphaned ReplicaSets/Pods after deletion | `--cascade=orphan` or broken ownerReferences | Delete them explicitly |
| Hard to find resource owners | No ownership labels/annotations | Enforce `team`/`owner` metadata with policy |

---

## 10.10 Exercises

### Exercise 1 — Concept check
1. Name three things a namespace scopes and three things it does **not** isolate.
2. Which objects are cluster-scoped? Give five examples.
3. What's the difference between a label and an annotation? When do you choose each?
4. What does a finalizer do, and why can it make a namespace hang?
5. A ResourceQuota exists but a Deployment applies successfully while Pods are missing. Why?
6. What's the effect of a LimitRange on Pods that already exist?
7. Why should production usually be a separate cluster rather than a namespace?
8. Why can't you make a Deployment's selector more specific after creation?

### Exercise 2 — Label design
Design a labeling scheme for a company with 5 teams, 3 environments, and applications composed of frontend/backend/data components. Specify: required labels and allowed values, which are used in selectors vs for reporting, which namespaces carry which labels, and three kubectl queries your on-call engineer would run (e.g., "all prod Pods owned by team X", "all data-tier Pods across envs"). Explain your decisions about stability and cardinality.

### Exercise 3 — Quota math
A namespace has `requests.cpu: 2`, `requests.memory: 4Gi`, `pods: 10`. A LimitRange supplies `defaultRequest: cpu=100m, memory=256Mi`. You deploy: Deployment A (3 replicas, requests 250m/512Mi), Deployment B (4 replicas, no resources set), and a Job with 5 parallel Pods requesting 200m/256Mi each. Compute how many Pods of each can run, which quota dimension binds first, and what messages you'd see. Then verify empirically.

### Exercise 4 — Break a namespace and fix it
Create a namespace where deletion hangs for **two different reasons** at once (for example, a ConfigMap with a custom finalizer and a PVC protected by `kubernetes.io/pvc-protection` because a Pod still mounts it). Diagnose using conditions and listing, then clean it up safely, explaining which fix is appropriate in each case and which is a hack.

### Exercise 5 — Namespace-as-a-service
Extend the template from Lab 10.8.7 with: a second RoleBinding giving a group `auditors` read-only (`view`) access; `automountServiceAccountToken: false` on the default ServiceAccount; a PodDisruptionBudget-free baseline; and a NetworkPolicy that allows DNS egress and ingress only from within the same namespace. Write a script `new-team.sh <name> <owner-email> <cpu-quota>` that renders the bundle (using `envsubst` or `sed`) and applies it, and a `delete-team.sh` that safely removes it, printing what will be deleted first.

### Exercise 6 — Prove quota and LimitRange behavior
Write a test script that creates a throwaway namespace, applies a quota and LimitRange, and asserts (exits non-zero on failure) that: (a) a Pod without resources gets defaults; (b) a Pod over `max` is rejected; (c) the 6th Pod is rejected when `pods: 5`; (d) a Deployment scaled beyond quota ends with fewer ready replicas and a `FailedCreate` event. Clean up at the end.

### Exercise 7 — Owner references
Create a Deployment and inspect the owner chain with `jq`/`jsonpath`. Then: (a) delete the Deployment with `--cascade=orphan`, (b) create a new Deployment with the same selector and show that it **adopts** the existing ReplicaSet (or explain precisely what happens and why a new ReplicaSet may or may not be created), (c) manually add an `ownerReference` to a ConfigMap pointing at a Deployment and show it is garbage-collected when the Deployment is deleted.

### Exercise 8 — Pod Security rollout plan
You must move an existing namespace from no Pod Security to `restricted` without breaking running apps. Describe and demonstrate the phased approach using `audit`/`warn` first, how to list the violating workloads, how to fix typical violations, and when to flip to `enforce`. Include the exact labels at each phase.

### Exercise 9 — Multi-tenancy design (analysis)
A company runs 12 product teams and one external-facing SaaS platform on Kubernetes. Propose a tenancy model: cluster topology (how many clusters, for what), namespace strategy, isolation layers (RBAC, quotas, NetworkPolicy, Pod Security, node pools/taints, runtime sandboxing), onboarding automation, cost allocation, and observability per tenant. Identify where soft multi-tenancy is acceptable and where hard is required, with the main risks of each.

### Exercise 10 — Challenge: `ns-audit`
Write `ns-audit` that scans all non-system namespaces and reports: missing `team`/owner metadata; missing ResourceQuota or LimitRange; Pods without requests/limits; workloads in `default`; namespaces without default-deny NetworkPolicy; Pod Security level labels (or absence); Services of type LoadBalancer/NodePort; and the top 5 namespaces by requested CPU. Output a table and exit non-zero if any critical finding exists.

---

## 10.11 Exercise Solutions

<details>
<summary><strong>Solution 1 — Concept check</strong></summary>

1. Scopes: object names; RBAC bindings/roles; quotas/limit ranges; policies; Secrets/ConfigMaps/ServiceAccounts references; DNS names. Does **not** isolate: network traffic (without NetworkPolicy), nodes/compute, cluster-scoped resources, kernel/runtime (shared), or CPU/memory without quotas/limits.
2. Nodes, PersistentVolumes, StorageClasses, Namespaces, ClusterRoles, ClusterRoleBindings, CRDs, IngressClasses, GatewayClasses, PriorityClasses.
3. Labels identify and are **selectable** (short values); annotations are for descriptive/tool metadata (large, not selectable). Use labels for anything a selector or query needs; annotations otherwise.
4. A finalizer blocks actual deletion until a controller finishes cleanup and removes it; if the controller is gone or broken, the object stays `Terminating`, so the namespace can't finish deleting.
5. The Deployment object is accepted; quota is enforced when the ReplicaSet creates Pods, so Pod creation fails (`FailedCreate`).
6. None: LimitRanges apply at admission to new Pods/PVCs only.
7. Namespaces share nodes, the control plane, and the API; a bug, cluster-admin mistake, noisy neighbor, or escape affects everything. Separate clusters give blast-radius isolation.
8. Selectors identify owned Pods; changing them would orphan existing Pods/ReplicaSets and cause controller conflicts, so the API makes `spec.selector` immutable.
</details>

<details>
<summary><strong>Solution 2 — Label design (sample)</strong></summary>

Required on every workload (and Pod template): `app.kubernetes.io/name`, `app.kubernetes.io/part-of`, `app.kubernetes.io/component` (`frontend|backend|data`), `team` (one of 5), `env` (`dev|staging|prod`), plus `app.kubernetes.io/version` (non-selector). Namespaces carry `team` and `env`. **Selectors** use only `app.kubernetes.io/name` (+ `instance` if multiple instances), stable forever; reporting labels (`team`, `env`, `component`, `version`) are not used in controller selectors so they can be corrected later. Cardinality is bounded (fixed enums, enforced by policy).
Queries:
```bash
kubectl get pods -A -l team=payments,env=prod
kubectl get pods -A -l app.kubernetes.io/component=data -L env,team
kubectl get pods -A -l 'env=prod,!team'        # prod Pods missing an owner
```
</details>

<details>
<summary><strong>Solution 3 — Quota math</strong></summary>

CPU requests: A = 3 × 250m = 750m; B = 4 × 100m (default) = 400m; Job = 5 × 200m = 1000m. Sum = 2150m > 2000m, so **not everything fits**. Memory: A = 1.5Gi; B = 4 × 256Mi = 1Gi; Job = 5 × 256Mi = 1.25Gi; sum = 3.75Gi ≤ 4Gi OK. Pods count: 3 + 4 + 5 = 12 > 10, so **`pods` binds first** (and CPU would bind next). The creation order matters: the first 10 Pods created succeed; the rest fail with `exceeded quota: ..., requested: pods=1, used: pods=10, limited: pods=10`. Whichever controller creates last (likely the Job's later Pods) is short. Verify with `kubectl describe quota` and `kubectl describe rs/job`.
Note that B's Pods have no resources set but are admitted because the LimitRange injects defaults.
</details>

<details>
<summary><strong>Solution 4 — Break a namespace and fix it</strong></summary>

```bash
kubectl create ns multi
kubectl -n multi apply -f - <<'EOF'
apiVersion: v1
kind: ConfigMap
metadata: { name: blocker, finalizers: ["example.com/block"] }
EOF
kubectl -n multi apply -f - <<'EOF'
apiVersion: v1
kind: PersistentVolumeClaim
metadata: { name: data }
spec: { accessModes: [ReadWriteOnce], resources: { requests: { storage: 1Gi } } }
---
apiVersion: v1
kind: Pod
metadata: { name: user }
spec:
  containers: [{ name: c, image: busybox:1.36, command: ["sleep","3600"], volumeMounts: [{ name: d, mountPath: /d }] }]
  volumes: [{ name: d, persistentVolumeClaim: { claimName: data } }]
EOF
kubectl delete ns multi --wait=false
```
Diagnosis: `kubectl get ns multi -o yaml` (conditions), `kubectl -n multi get all,pvc,cm`. The PVC finalizer `kubernetes.io/pvc-protection` clears **by itself** once the Pod is gone (the namespace controller deletes the Pod first, so normally it resolves); if the Pod is stuck (node down), fix the node/volume issue. The custom finalizer needs its owning controller (appropriate fix: deploy/repair that controller) or, if the owner is truly gone and no external cleanup is needed, clear it: `kubectl -n multi patch cm blocker --type=merge -p '{"metadata":{"finalizers":null}}'`. Patching the Namespace's `/finalize` directly is the hack that can leave external resources orphaned.
</details>

<details>
<summary><strong>Solution 5 — Namespace-as-a-service</strong></summary>

Additions (YAML fragments):
```yaml
apiVersion: rbac.authorization.k8s.io/v1
kind: RoleBinding
metadata: { name: auditors-view, namespace: ${NS} }
subjects: [{ kind: Group, name: auditors, apiGroup: rbac.authorization.k8s.io }]
roleRef: { kind: ClusterRole, name: view, apiGroup: rbac.authorization.k8s.io }
---
apiVersion: v1
kind: ServiceAccount
metadata: { name: default, namespace: ${NS} }
automountServiceAccountToken: false
---
apiVersion: networking.k8s.io/v1
kind: NetworkPolicy
metadata: { name: baseline, namespace: ${NS} }
spec:
  podSelector: {}
  policyTypes: [Ingress, Egress]
  ingress:
    - from: [{ podSelector: {} }]                       # same namespace only
  egress:
    - to: [{ podSelector: {} }]                         # same namespace
    - to:                                               # DNS
        - namespaceSelector: { matchLabels: { kubernetes.io/metadata.name: kube-system } }
          podSelector: { matchLabels: { k8s-app: kube-dns } }
      ports: [{ protocol: UDP, port: 53 }, { protocol: TCP, port: 53 }]
```
`new-team.sh`:
```bash
#!/usr/bin/env bash
set -euo pipefail
export NS="${1:?name}" OWNER="${2:?email}" CPU="${3:?cpu quota}"
envsubst < namespace-template.yaml.tpl | kubectl apply -f -
kubectl describe ns "$NS" | head -30
```
`delete-team.sh`:
```bash
#!/usr/bin/env bash
set -euo pipefail
NS="${1:?name}"
echo "Will delete namespace $NS containing:"
kubectl api-resources --verbs=list --namespaced -o name | xargs -n1 kubectl get --show-kind --ignore-not-found -n "$NS" 2>/dev/null
read -r -p "Type the namespace name to confirm: " c; [ "$c" = "$NS" ] || { echo aborted; exit 1; }
kubectl delete namespace "$NS"
```
(Use `${VAR}` placeholders in the template so `envsubst` only replaces what you intend; restrict with `envsubst '$NS $OWNER $CPU'`.)
</details>

<details>
<summary><strong>Solution 6 — Test script (sketch)</strong></summary>

```bash
#!/usr/bin/env bash
set -uo pipefail
NS=qtest-$RANDOM; fail=0
ok()  { echo "PASS: $1"; }
bad() { echo "FAIL: $1"; fail=1; }
kubectl create ns $NS >/dev/null
kubectl apply -n $NS -f - >/dev/null <<'EOF'
apiVersion: v1
kind: ResourceQuota
metadata: { name: q }
spec: { hard: { pods: "5", requests.cpu: "2", limits.cpu: "4", requests.memory: 2Gi, limits.memory: 4Gi } }
---
apiVersion: v1
kind: LimitRange
metadata: { name: l }
spec:
  limits:
    - type: Container
      defaultRequest: { cpu: 100m, memory: 64Mi }
      default: { cpu: 200m, memory: 128Mi }
      max: { cpu: "1", memory: 512Mi }
EOF
# (a) defaults
kubectl run p0 -n $NS --image=nginx:1.27 >/dev/null
[ "$(kubectl get pod p0 -n $NS -o jsonpath='{.spec.containers[0].resources.requests.cpu}')" = "100m" ] && ok defaults || bad defaults
# (b) over max
kubectl run big -n $NS --image=nginx:1.27 --overrides='{"spec":{"containers":[{"name":"big","image":"nginx:1.27","resources":{"limits":{"cpu":"2","memory":"64Mi"}}}]}}' 2>&1 | grep -q "maximum cpu" && ok max || bad max
# (c) pods: 5
for i in 1 2 3 4; do kubectl run p$i -n $NS --image=nginx:1.27 >/dev/null; done
kubectl run p5 -n $NS --image=nginx:1.27 2>&1 | grep -q "exceeded quota" && ok podcount || bad podcount
# (d) deployment beyond quota
kubectl delete pod --all -n $NS --now >/dev/null
kubectl create deployment d -n $NS --image=nginx:1.27 --replicas=8 >/dev/null; sleep 10
[ "$(kubectl get deploy d -n $NS -o jsonpath='{.status.readyReplicas}')" -lt 8 ] && ok fewer-replicas || bad fewer-replicas
kubectl get events -n $NS --field-selector reason=FailedCreate | grep -q quota && ok failedcreate || bad failedcreate
kubectl delete ns $NS --wait=false >/dev/null
exit $fail
```
</details>

<details>
<summary><strong>Solution 7 — Owner references</strong></summary>

```bash
kubectl create deployment own --image=nginx:1.27 --replicas=2
kubectl get rs -l app=own -o jsonpath='{.items[0].metadata.ownerReferences[0].kind}/{.items[0].metadata.ownerReferences[0].name}{"\n"}'
kubectl delete deployment own --cascade=orphan
kubectl get rs,pods -l app=own                # remain, ownerless
kubectl create deployment own --image=nginx:1.27 --replicas=2     # same selector app=own, same template
kubectl get rs -l app=own                      # the new Deployment ADOPTS the existing ReplicaSet if its pod-template-hash matches the new template; otherwise it creates a new ReplicaSet and the orphan is left alone
```
Adoption happens when the orphan ReplicaSet's labels/selector match the Deployment's selector and its Pod template hash matches; since the template is identical here, it is adopted and no new Pods are created. For (c):
```bash
UID=$(kubectl get deploy own -o jsonpath='{.metadata.uid}')
kubectl apply -f - <<EOF
apiVersion: v1
kind: ConfigMap
metadata:
  name: child
  ownerReferences:
    - { apiVersion: apps/v1, kind: Deployment, name: own, uid: $UID }
EOF
kubectl delete deployment own
kubectl get cm child         # NotFound shortly after: garbage-collected
```
</details>

<details>
<summary><strong>Solution 8 — Pod Security rollout plan</strong></summary>

1. **Audit first:** `kubectl label ns app pod-security.kubernetes.io/audit=restricted pod-security.kubernetes.io/warn=restricted` (no enforcement; audit log + client warnings on new Pods).
2. **Find violations without disrupting:** server-side dry-run of the label shows existing offenders: `kubectl label --dry-run=server --overwrite ns app pod-security.kubernetes.io/enforce=restricted` prints warnings listing violating Pods. Also review audit events and `kubectl get pods -o json | jq` for `securityContext` gaps.
3. **Fix workloads:** set `runAsNonRoot`, `seccompProfile: RuntimeDefault`, `allowPrivilegeEscalation: false`, `capabilities.drop: [ALL]`, avoid hostPath/hostNetwork, switch to unprivileged images, add `emptyDir` for writable paths.
4. **Stage enforcement:** enforce `baseline` first (`enforce=baseline`, keep `warn/audit=restricted`), watch for rejections, then move to `enforce=restricted` when clean; pin `enforce-version` for predictability, then update deliberately.
5. **Prevent regressions:** CI check with the same labels on a test namespace; policy engine (Chapter 19).
Remember PSA checks **Pods at creation**: running Pods keep running; controllers recreating Pods are rejected if non-compliant (existing Deployments then appear to lose replicas).
</details>

<details>
<summary><strong>Solution 9 — Multi-tenancy design (sample)</strong></summary>

**Topology:** separate clusters for prod and non-prod; a dedicated cluster (or isolated node pools + sandbox runtime) for the SaaS platform's tenant-facing workloads; per-region clusters as needed. **Internal teams (soft):** one namespace per team-env (`team-env`), standard bundle (quota, limits, RBAC via SSO groups, default-deny NetworkPolicy, `restricted/baseline` PSA, ownership labels). **SaaS (hard):** if tenants run untrusted code, use cluster-per-tenant or vcluster + sandboxed runtimes (gVisor/Kata), dedicated node pools with taints, strict egress controls and per-tenant encryption/KMS keys; if tenants only use your app, namespace-per-tenant with strong policies may suffice. **Automation:** GitOps repo of tenants → generated namespaces/policies; admission policies enforcing labels, registries, resource settings. **Cost:** labels + namespace-level showback (OpenCost). **Observability:** per-namespace dashboards/alerts, audit logs, per-tenant log/metric routing. **Risks:** soft: noisy neighbors, mistakes, shared control plane; hard: operational overhead and cost; both need patching discipline.
</details>

<details>
<summary><strong>Solution 10 — ns-audit (sketch)</strong></summary>

```bash
ns-audit() {
  local crit=0 sys='^(kube-system|kube-public|kube-node-lease|default)$'
  printf "%-22s %-6s %-6s %-6s %-8s %-10s %s\n" NAMESPACE TEAM QUOTA LIMITS NETPOL PSA FLAGS
  for ns in $(kubectl get ns -o jsonpath='{.items[*].metadata.name}'); do
    [[ $ns =~ $sys ]] && continue
    team=$(kubectl get ns $ns -o jsonpath='{.metadata.labels.team}')
    q=$(kubectl get resourcequota -n $ns --no-headers 2>/dev/null | wc -l)
    l=$(kubectl get limitrange   -n $ns --no-headers 2>/dev/null | wc -l)
    np=$(kubectl get networkpolicy -n $ns --no-headers 2>/dev/null | wc -l)
    psa=$(kubectl get ns $ns -o jsonpath='{.metadata.labels.pod-security\.kubernetes\.io/enforce}')
    flags=""
    [ -z "$team" ] && flags+="no-team "
    [ "$q" -eq 0 ] && flags+="no-quota " && crit=1
    [ "$l" -eq 0 ] && flags+="no-limitrange "
    [ "$np" -eq 0 ] && flags+="no-netpol "
    [ -z "$psa" ] && flags+="no-psa "
    nores=$(kubectl get pods -n $ns -o json | jq '[.items[].spec.containers[] | select(.resources.requests==null)] | length')
    [ "$nores" -gt 0 ] && flags+="pods-without-requests($nores) "
    lb=$(kubectl get svc -n $ns -o json | jq '[.items[] | select(.spec.type=="LoadBalancer" or .spec.type=="NodePort")] | length')
    [ "$lb" -gt 0 ] && flags+="exposed-svc($lb) "
    printf "%-22s %-6s %-6s %-6s %-8s %-10s %s\n" $ns "${team:--}" $q $l $np "${psa:--}" "$flags"
  done
  echo "--- workloads in default:"; kubectl get deploy,sts,ds,job,cronjob -n default --no-headers 2>/dev/null
  echo "--- top 5 namespaces by requested CPU (millicores):"
  kubectl get pods -A -o json | jq -r '[.items[] | {ns:.metadata.namespace, cpu:([.spec.containers[].resources.requests.cpu // "0"] | map(if endswith("m") then (.[:-1]|tonumber) else (tonumber*1000) end) | add)}] | group_by(.ns) | map({ns:.[0].ns, cpu:(map(.cpu)|add)}) | sort_by(-.cpu) | .[:5][] | "\(.ns)\t\(.cpu)"'
  return $crit
}
```
(Requires `jq`.)
</details>

---

## 10.12 Quick Reference Cheat Sheet

```bash
# ---------- Namespaces ----------
kubectl create ns NAME ; kubectl get ns --show-labels ; kubectl describe ns NAME
kubectl get <kind> -n NS | -A
kubectl config set-context --current --namespace=NS
kubectl api-resources --namespaced=true|false
kubectl api-resources --verbs=list --namespaced -o name | xargs -n1 kubectl get --show-kind --ignore-not-found -n NS
kubectl delete ns NAME        # deletes everything inside

# ---------- Labels / selectors ----------
kubectl get pods -l k=v | -l 'k in (a,b)' | -l 'k notin (a)' | -l k | -l '!k' | -L k1,k2 | --show-labels
kubectl label <kind> NAME k=v [--overwrite] ; kubectl label <kind> NAME k-
kubectl label pods -l sel k=v          # bulk
kubectl delete <kind> -l k=v

# ---------- Annotations ----------
kubectl annotate <kind> NAME key=value [--overwrite] ; kubectl annotate <kind> NAME key-

# ---------- Quota / limits ----------
kubectl describe quota -n NS ; kubectl describe limitrange -n NS
kubectl get resourcequota,limitrange -n NS
kubectl describe rs -n NS | grep -A3 FailedCreate

# ---------- Deletion / finalizers ----------
kubectl delete <kind> NAME --cascade=background|foreground|orphan
kubectl get <kind> NAME -o jsonpath='{.metadata.deletionTimestamp} {.metadata.finalizers}'
kubectl patch <kind> NAME --type=merge -p '{"metadata":{"finalizers":null}}'     # last resort
```

```yaml
# ---------- Recommended labels ----------
app.kubernetes.io/name: web
app.kubernetes.io/instance: web-prod
app.kubernetes.io/version: "1.4.2"
app.kubernetes.io/component: frontend
app.kubernetes.io/part-of: shop
app.kubernetes.io/managed-by: helm
# ---------- Namespace Pod Security ----------
pod-security.kubernetes.io/enforce: baseline|restricted|privileged
pod-security.kubernetes.io/warn: restricted
pod-security.kubernetes.io/audit: restricted
# ---------- Quota scopes ----------
Terminating | NotTerminating | BestEffort | NotBestEffort | PriorityClass
```

**Limits to remember:** label value ≤ 63 chars · annotations ≤ 256 KiB total · namespace name ≤ 63 chars · quotas/limit ranges apply to **new** objects only.

---

## 10.13 Chapter Summary

- **Namespaces** partition names, RBAC, quotas, policies, and DNS: they are **not** a network, node, or kernel isolation boundary on their own. Avoid `default`; prefer separate clusters for prod vs non-prod; automate namespace creation from a template.
- **Labels** (≤ 63-char strings) identify and **select**: Services, controllers, policies, scheduling, and `kubectl` all rely on them. Use `app.kubernetes.io/*` plus a few organizational labels, keep selector labels stable and minimal, bound cardinality, and enforce standards with policy.
- **Annotations** carry non-selectable metadata (ownership, runbooks, build info, tool config); only changes under the Pod **template** cause rollouts.
- **ownerReferences** drive garbage collection (background/foreground/orphan); **finalizers** gate deletion until cleanup finishes: orphaned finalizers are the classic cause of `Terminating` namespaces.
- **ResourceQuota** limits aggregate resources/object counts per namespace at admission (ReplicaSets show `FailedCreate`, not `kubectl apply` errors); **LimitRange** supplies defaults and per-object min/max/ratio. Together with RBAC, Pod Security labels, and NetworkPolicy they form a repeatable **namespace-as-a-service** baseline.
- Good organization is **conventions + automation**: ownership metadata, naming, required labels, cost allocation, and lifecycle cleanup.

---

## 10.14 Self-Assessment Quiz

**1.** Which is **cluster-scoped**?
A) Deployment  B) ConfigMap  C) PersistentVolume  D) Secret

**2.** A namespace stays in `Terminating`. What are two likely causes?

**3.** What does `kubectl get pods -l '!team'` return?

**4.** A Deployment applies fine but only 3 of 5 replicas run, and `kubectl describe rs` shows `exceeded quota`. What's happening?

**5.** What does a LimitRange `defaultRequest` do?

**6.** True or false: namespaces block network traffic between them by default.

**7.** How is an annotation different from a label with respect to selectors?

**8.** Which cascading delete mode leaves the dependent Pods running?
A) background  B) foreground  C) orphan

**9.** Which label is automatically set on every namespace?

**10.** You label a namespace `pod-security.kubernetes.io/enforce=restricted`. What happens to Pods that are already running and violate it?

**11.** Why is putting `version` in a Deployment's selector a bad idea?

**12.** What does the built-in `edit` ClusterRole **not** allow, which keeps tenants from removing their own guardrails?

<details>
<summary><strong>Answers</strong></summary>

1. **C**.
2. A finalizer with no controller to clear it; an unavailable APIService/webhook; a deleted CRD with remaining custom resources; stuck Pods/volumes.
3. Objects that do **not** have a `team` label at all.
4. A ResourceQuota is blocking the ReplicaSet from creating more Pods (admission rejects the extra Pods); raise the quota or reduce requests.
5. Injects a default resource **request** into containers that don't specify one (and is considered when checking quotas/min/max).
6. **False.** All Pods can talk to all Pods unless you add NetworkPolicy and use an enforcing CNI.
7. Annotations are not selectable and can't be used in `-l`/selectors; labels are.
8. **C**.
9. `kubernetes.io/metadata.name=<namespace-name>`.
10. They keep running (PSA acts on creation); but controllers that recreate them will have new Pods rejected, and you get warnings when applying the label.
11. Selectors are immutable and must stay stable; version changes with every release, so you'd have to recreate the Deployment (and risk overlapping selectors).
12. It can't modify ResourceQuotas/LimitRanges (or create Roles/RoleBindings), so tenants can't change their own limits or grant themselves more access.
</details>

---

## 10.15 Further Reading

- Namespaces: <https://kubernetes.io/docs/concepts/overview/working-with-objects/namespaces/>
- Labels and Selectors: <https://kubernetes.io/docs/concepts/overview/working-with-objects/labels/>
- Recommended Labels: <https://kubernetes.io/docs/concepts/overview/working-with-objects/common-labels/>
- Annotations: <https://kubernetes.io/docs/concepts/overview/working-with-objects/annotations/>
- Well-Known Labels, Annotations and Taints: <https://kubernetes.io/docs/reference/labels-annotations-taints/>
- Owners and Dependents; Garbage Collection; Finalizers: <https://kubernetes.io/docs/concepts/architecture/garbage-collection/> and <https://kubernetes.io/docs/concepts/overview/working-with-objects/finalizers/>
- Resource Quotas: <https://kubernetes.io/docs/concepts/policy/resource-quotas/>
- Limit Ranges: <https://kubernetes.io/docs/concepts/policy/limit-range/>
- Pod Security Admission and Standards: <https://kubernetes.io/docs/concepts/security/pod-security-admission/>
- Multi-tenancy: <https://kubernetes.io/docs/concepts/security/multi-tenancy/>
- Troubleshoot a stuck namespace (Kubernetes docs and community guides): search "namespace stuck terminating finalizers"

---

## Cleanup Checklist (before Part 3)

- [ ] All lab namespaces deleted (`team-a`…`team-d`, `fleet`, `quota-demo`, `psa-demo`, `gc-demo`)
- [ ] Context namespace back to `default`
- [ ] You can explain what namespaces do and don't isolate, and list the guardrails of a namespace template
- [ ] Manifests and templates saved in `~/k8s-course/ch10/`

**Next up → Part 3 — Storage and Stateful Workloads: Chapter 11: Volumes and Persistent Storage**
