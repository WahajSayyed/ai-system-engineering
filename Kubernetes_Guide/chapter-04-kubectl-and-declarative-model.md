# Chapter 4: kubectl Essentials and the Declarative Model

> **Part 1 — Foundations** | Estimated time: 5–6 hours | Level: Beginner

## What you will learn

By the end of this chapter you will be able to:

- Explain the difference between **imperative** and **declarative** management, and when to use each
- Read and write Kubernetes YAML confidently, and avoid the classic YAML traps
- Use the structure of a `kubectl` command, resource names, and short names
- Control output with `-o wide|yaml|json|jsonpath|custom-columns`, sorting, and selectors
- Use labels, selectors, and namespaces to organize and query objects
- Create, update, patch, diff, and delete objects safely (`apply`, `create`, `replace`, `edit`, `patch`, `diff`, `--dry-run`)
- Understand how `kubectl apply` merges changes (three-way merge) and what server-side apply adds
- Look up any field with `kubectl explain` and discover resources with `kubectl api-resources`
- Debug with `describe`, `logs`, `exec`, `port-forward`, `cp`, and events
- Script kubectl reliably with `wait`, `-o name`, and exit codes
- Work fast: aliases, generators, and `--dry-run=client -o yaml`

## Prerequisites

- Chapters 1–3 completed
- The `kind-dev` cluster running (`kubectl get nodes` shows all nodes `Ready`)
- `kubectl` completion and the `k` alias configured (Chapter 3)

---

## 4.1 Imperative vs Declarative Management

Kubernetes offers three ways to manage objects. Understanding them is the key to using `kubectl` well.

### 4.1.1 The three techniques

| Technique | Example | You tell Kubernetes... | Good for |
|---|---|---|---|
| **Imperative commands** | `kubectl create deployment web --image=nginx` | *what to do* ("create this") | Quick experiments, one-off tasks, debugging |
| **Imperative object configuration** | `kubectl create -f web.yaml`, `kubectl replace -f web.yaml` | *what to do*, using a file | Rare; explicit control |
| **Declarative object configuration** | `kubectl apply -f web.yaml` | *what you want*; Kubernetes works out the changes | **Production, GitOps, team workflows** |

```
 Imperative:   "Create a Deployment. Now scale it to 5. Now change the image."
               (history of actions; hard to reproduce)

 Declarative:  "Here is the file describing the final state I want."
               (kubectl compares it with the cluster and makes only the needed changes)
```

### 4.1.2 Why declarative wins for real systems

- **Reproducible:** the same file yields the same result, anywhere
- **Reviewable:** manifests live in Git; changes go through pull requests
- **Auditable:** Git history is your change log
- **Idempotent:** applying the same file twice changes nothing the second time
- **Recoverable:** rebuild a whole environment from files

> **Rule of thumb:** Use imperative commands to *explore and generate*; use declarative files to *run things that matter*. A very common professional workflow is to generate a skeleton with `--dry-run=client -o yaml`, save it to a file, edit it, and `apply` it.

### 4.1.3 Don't mix styles on the same object

If you create an object with `apply` and later change it with imperative commands (`kubectl scale`, `kubectl edit`), your file and the live object drift apart. The next `apply` may silently revert your manual change. Pick one style per object and stick to it. (You will see this happen in the lab.)

### 4.1.4 How `kubectl apply` works: the three-way merge

When you `apply`, kubectl compares **three** things:

```
  1. Last applied config   (stored in an annotation on the live object)
  2. Live config           (what's currently in the cluster)
  3. New manifest          (the file you're applying now)

  ─► fields in the new file are set
  ─► fields that were in "last applied" but are now missing from the file are REMOVED
  ─► fields set by others (controllers, autoscalers) but never in your file are LEFT ALONE
```

The "last applied" copy lives in the annotation `kubectl.kubernetes.io/last-applied-configuration`:

```bash
kubectl apply view-last-applied deployment/web
```

### 4.1.5 Server-side apply (SSA) in a nutshell

Newer clusters support **server-side apply**: the API server (not kubectl) tracks **which manager owns which field** (`metadata.managedFields`).

```bash
kubectl apply --server-side -f web.yaml
kubectl apply --server-side --force-conflicts -f web.yaml     # take ownership of conflicting fields
```

| Client-side apply | Server-side apply |
|---|---|
| Merge logic runs in kubectl | Merge logic runs in the API server |
| Uses last-applied annotation | Uses `managedFields` (per-field ownership) |
| Conflicts silently overwrite | Conflicts are detected and reported |
| Fine for humans | Better for controllers, GitOps tools, multiple teams |

Most tools (Argo CD, Flux, operators, and newer Helm versions) increasingly use SSA. Knowing it exists is enough for now; details are in Chapter 32.

---

## 4.2 YAML: The Language of Kubernetes

Kubernetes accepts YAML and JSON. YAML is a superset of JSON that is easier to read.

### 4.2.1 YAML syntax refresher

```yaml
# This is a comment

# Scalars (strings, numbers, booleans, null)
name: web                 # string (no quotes needed)
replicas: 3               # integer
ratio: 0.5                # float
enabled: true             # boolean
nothing: null             # null
quoted: "hello: world"    # quotes needed because of the colon

# Map (dictionary): key/value pairs, indentation defines nesting
metadata:
  name: web
  labels:
    app: web
    tier: frontend

# List (sequence): each item starts with "- "
ports:
  - 80
  - 443

# List of maps (extremely common in Kubernetes)
containers:
  - name: nginx
    image: nginx:1.27
    ports:
      - containerPort: 80
  - name: sidecar
    image: busybox:1.36

# Inline (flow) style; equals JSON
labels: { app: web, tier: frontend }
args: ["--port", "8080"]

# Multi-line strings
script: |                 # "|" keeps newlines exactly
  echo one
  echo two
description: >            # ">" folds newlines into spaces
  This is one long
  sentence.
```

**Multiple objects in one file** are separated by `---`:

```yaml
apiVersion: v1
kind: Namespace
metadata:
  name: demo
---
apiVersion: v1
kind: ConfigMap
metadata:
  name: settings
  namespace: demo
```

### 4.2.2 The classic YAML traps

| Trap | Problem | Fix |
|---|---|---|
| **Tabs** | YAML forbids tab indentation | Use **spaces** (2 per level); configure your editor |
| **Inconsistent indentation** | Changes the structure silently or errors | Use an editor with YAML support and visible whitespace |
| **Unquoted `yes`, `no`, `on`, `off`** | Parsed as booleans by Kubernetes' YAML parser | Quote them: `"yes"` |
| **Numbers where strings are required** | e.g., env var `value: 8080` → error (must be string) | `value: "8080"` |
| **Version-looking numbers** | `version: 1.10` becomes the float `1.1` | Quote: `"1.10"` |
| **Leading zeros** | `0755` may be read as octal | Quote if it should be a string |
| **Special characters** (`:`, `#`, `{`, `*`, `&`, `!`) | Break parsing | Quote the string |
| **Missing space after `-` or `:`** | `key:value` is a single string | `key: value` |
| **List vs map confusion** | `containers:` needs a **list** | Start items with `- ` |

### 4.2.3 Anatomy of a Kubernetes manifest

Nearly every object has four top-level fields:

```yaml
apiVersion: apps/v1        # which API group/version defines this kind
kind: Deployment           # the type of object
metadata:                  # identity: name, namespace, labels, annotations
  name: web
  namespace: default
  labels:
    app: web
spec:                      # the DESIRED state (structure depends on kind)
  replicas: 2
  selector:
    matchLabels:
      app: web
  template:
    metadata:
      labels:
        app: web
    spec:
      containers:
        - name: nginx
          image: nginx:1.27
          ports:
            - containerPort: 80
# status: is added by the system (never write it yourself)
```

**How do I know which `apiVersion` and fields to use?** Never guess. Ask the cluster:

```bash
kubectl api-resources | grep -i deployment      # shows APIVERSION (group) and KIND
kubectl explain deployment                       # docs + apiVersion
kubectl explain deployment.spec.strategy         # drill into any field
```

Some kinds (ConfigMap, Secret, Service, Pod, Namespace, PersistentVolumeClaim…) live in the **core group** and use `apiVersion: v1`. Most others use `apps/v1`, `batch/v1`, `networking.k8s.io/v1`, `rbac.authorization.k8s.io/v1`, and so on.

---

## 4.3 Anatomy of a kubectl Command

```
kubectl  [command]  [TYPE]  [NAME]  [flags]
   │         │         │       │        │
   │         │         │       │        └─ -n namespace, -o output, -l selector, -f file ...
   │         │         │       └────────── specific object (optional)
   │         │         └────────────────── resource type: pods, deployments, svc ...
   │         └──────────────────────────── get, describe, apply, delete, logs ...
   └────────────────────────────────────── the CLI
```

Examples:

```bash
kubectl get pods                       # all Pods in the current namespace
kubectl get pod web-abc123             # one specific Pod
kubectl get pod,svc                    # multiple types
kubectl get pod/web-abc123 svc/web     # TYPE/NAME form
kubectl describe deployment web
kubectl delete -f web.yaml
```

### 4.3.1 Resource names and short names

Types work in singular, plural, or short form:

| Resource | Short name | Resource | Short name |
|---|---|---|---|
| pods | `po` | namespaces | `ns` |
| services | `svc` | nodes | `no` |
| deployments | `deploy` | configmaps | `cm` |
| replicasets | `rs` | persistentvolumes | `pv` |
| daemonsets | `ds` | persistentvolumeclaims | `pvc` |
| statefulsets | `sts` | serviceaccounts | `sa` |
| ingresses | `ing` | horizontalpodautoscalers | `hpa` |
| cronjobs | `cj` | networkpolicies | `netpol` |
| endpoints | `ep` | storageclasses | `sc` |

Find all of them: `kubectl api-resources` (the SHORTNAMES column).

### 4.3.2 The command families

| Family | Commands |
|---|---|
| **Create/update** | `create`, `apply`, `replace`, `edit`, `patch`, `set`, `label`, `annotate`, `scale`, `autoscale` |
| **Inspect** | `get`, `describe`, `explain`, `api-resources`, `api-versions`, `diff`, `events` |
| **Debug** | `logs`, `exec`, `attach`, `port-forward`, `cp`, `top`, `debug`, `run` |
| **Delete** | `delete` |
| **Rollouts** | `rollout status\|history\|undo\|restart\|pause\|resume` |
| **Config & access** | `config`, `auth can-i`, `cluster-info`, `version` |
| **Wait/scripting** | `wait`, `-o name`, `-o jsonpath` |

### 4.3.3 Global flags worth memorizing

| Flag | Meaning |
|---|---|
| `-n <ns>` / `--namespace` | Target namespace |
| `-A` / `--all-namespaces` | All namespaces |
| `-o <fmt>` | Output format |
| `-f <file\|dir\|url>` | Manifest source (`-` = stdin; `-R` recurses directories) |
| `-l <selector>` | Filter by labels |
| `--field-selector` | Filter by fields |
| `-w` / `--watch` | Stream changes |
| `--context <name>` | Use a specific kubeconfig context for this command |
| `-v=<0-9>` | Verbosity (6 shows HTTP calls) |
| `--dry-run=client\|server` | Simulate without persisting |
| `--as <user>` | Impersonate a user (test RBAC) |

---

## 4.4 Controlling Output

### 4.4.1 Formats

```bash
kubectl get pods                       # default table
kubectl get pods -o wide               # + node, IP, and more
kubectl get pod web-abc -o yaml        # full object (spec + status)
kubectl get pod web-abc -o json
kubectl get pods -o name               # pod/web-abc  (great for scripts)
kubectl get pods --show-labels
kubectl get pods -L app,tier           # label values as columns
kubectl get pods --no-headers
kubectl get pods -w                    # watch for changes
kubectl get pods -A                    # all namespaces
```

### 4.4.2 JSONPath

Extract exactly the fields you need:

```bash
# Names of all Pods
kubectl get pods -o jsonpath='{.items[*].metadata.name}'

# One per line, with IP
kubectl get pods -o jsonpath='{range .items[*]}{.metadata.name}{"\t"}{.status.podIP}{"\n"}{end}'

# A single field of one object
kubectl get deploy web -o jsonpath='{.spec.replicas}'

# Container images used across the cluster
kubectl get pods -A -o jsonpath='{range .items[*]}{.spec.containers[*].image}{"\n"}{end}' | tr ' ' '\n' | sort | uniq -c
```

### 4.4.3 Custom columns and sorting

```bash
kubectl get pods -o custom-columns=NAME:.metadata.name,NODE:.spec.nodeName,IP:.status.podIP,STATUS:.status.phase

kubectl get pods --sort-by=.metadata.creationTimestamp
kubectl get pods --sort-by=.status.startTime
kubectl get events --sort-by=.lastTimestamp
```

### 4.4.4 Using jq (very handy)

```bash
kubectl get pods -o json | jq -r '.items[] | "\(.metadata.name)  \(.status.phase)"'
kubectl get nodes -o json | jq '.items[].status.capacity'
```

### 4.4.5 Watching and `get all`

```bash
kubectl get pods -w                    # Ctrl+C to stop
kubectl get all                        # NOT everything! only Pods, Services, Deployments, ReplicaSets, DaemonSets, StatefulSets, Jobs, CronJobs
```

`get all` omits ConfigMaps, Secrets, PVCs, Ingresses, and many more. Never rely on it as an inventory.

---

## 4.5 Labels, Selectors, and Annotations

### 4.5.1 Labels

**Labels** are key/value pairs on objects that identify and group them. They are how Kubernetes wires things together: Services find Pods, Deployments find ReplicaSets, and so on.

```yaml
metadata:
  labels:
    app.kubernetes.io/name: web
    app.kubernetes.io/component: frontend
    env: staging
    tier: frontend
```

- Keys: optional prefix + `/` + name (`example.com/team`). Names ≤ 63 chars: alphanumerics, `-`, `_`, `.`
- Values: ≤ 63 chars, start/end alphanumeric (empty allowed)
- Kubernetes reserves `kubernetes.io/` and `k8s.io/` prefixes
- **Recommended labels:** `app.kubernetes.io/name`, `/instance`, `/version`, `/component`, `/part-of`, `/managed-by`

### 4.5.2 Selectors

```bash
# Equality-based
kubectl get pods -l app=web
kubectl get pods -l app=web,tier=frontend          # AND
kubectl get pods -l 'env!=prod'

# Set-based
kubectl get pods -l 'env in (staging,prod)'
kubectl get pods -l 'env notin (dev)'
kubectl get pods -l 'tier'                          # has the label
kubectl get pods -l '!tier'                         # doesn't have it

# Field selectors (limited fields)
kubectl get pods --field-selector status.phase=Running
kubectl get pods --field-selector spec.nodeName=dev-worker
kubectl get pods -A --field-selector metadata.namespace!=kube-system
```

In manifests, selectors look like:

```yaml
selector:
  matchLabels:            # equality
    app: web
  matchExpressions:       # set-based
    - { key: env, operator: In, values: [staging, prod] }
```

### 4.5.3 Managing labels

```bash
kubectl label pod web-abc env=staging
kubectl label pod web-abc env=prod --overwrite      # change an existing label
kubectl label pod web-abc env-                      # remove (trailing dash)
kubectl label pods -l app=web tier=frontend         # many at once
kubectl label nodes dev-worker disk=ssd             # nodes have labels too
```

### 4.5.4 Annotations

**Annotations** are non-identifying metadata (build info, tool configuration, notes). They can be large and are **not** used for selection.

```bash
kubectl annotate deployment web owner="team-platform" description="Front-end web"
kubectl annotate deployment web owner-           # remove
```

| Labels | Annotations |
|---|---|
| Identify and select | Attach arbitrary info |
| Used by selectors | Not selectable |
| Short values | Can be large |
| e.g. `app=web` | e.g. `kubectl.kubernetes.io/last-applied-configuration`, ingress settings |

---

## 4.6 Namespaces (a First Look)

Namespaces partition a cluster into virtual sub-clusters (names are unique *within* a namespace).

| Namespace | Purpose |
|---|---|
| `default` | Where objects go when you don't specify |
| `kube-system` | Kubernetes system components |
| `kube-public` | Publicly readable data (rarely used) |
| `kube-node-lease` | Node heartbeat Leases |

```bash
kubectl get namespaces
kubectl create namespace dev
kubectl get pods -n dev
kubectl get pods -A
kubectl config set-context --current --namespace=dev     # change the default
kubectl delete namespace dev                              # DELETES everything inside it!
```

Some resources are **cluster-scoped** (Nodes, PersistentVolumes, Namespaces, StorageClasses, ClusterRoles): they have no namespace. Check with `kubectl api-resources --namespaced=false`. Chapter 10 covers namespaces in depth.

> **Tip:** put `namespace:` in your manifests' metadata, or pass `-n` on the command line. Applying a manifest that specifies a *different* namespace than `-n` produces an error, which protects you from accidents.

---

## 4.7 Creating and Changing Objects

### 4.7.1 `create` vs `apply`

```bash
kubectl create -f web.yaml     # fails with AlreadyExists if the object exists
kubectl apply  -f web.yaml     # creates OR updates (idempotent) ✔
```

Use `create` for one-off objects or when you *want* failure on duplicates. Use `apply` for everything you maintain.

### 4.7.2 Applying files, directories, URLs

```bash
kubectl apply -f web.yaml
kubectl apply -f ./manifests/               # every .yaml/.yml/.json in the folder
kubectl apply -R -f ./manifests/            # recursive
kubectl apply -f https://example.com/app.yaml
cat web.yaml | kubectl apply -f -           # from stdin
kubectl apply -k ./overlay                  # Kustomize (Chapter 23)
```

### 4.7.3 Safe changes: `--dry-run`, `diff`, `--validate`

```bash
kubectl apply -f web.yaml --dry-run=client         # local check; nothing sent for persistence
kubectl apply -f web.yaml --dry-run=server         # server runs validation + admission, nothing persisted
kubectl diff -f web.yaml                           # shows exactly what would change
```

`kubectl diff` exit codes: `0` = no differences, `1` = differences found, `>1` = error. Useful in CI.

**Best practice pipeline:** `diff` → `apply --dry-run=server` → `apply`.

### 4.7.4 Editing live objects

```bash
kubectl edit deployment web              # opens $EDITOR with the live object; saves on exit
KUBE_EDITOR="nano" kubectl edit deploy web
kubectl replace -f web.yaml              # replaces the whole object (must exist)
kubectl replace --force -f web.yaml      # delete + recreate (causes downtime for Pods)
```

`edit` is convenient for debugging but leaves no record in Git. Prefer editing the file and `apply`.

### 4.7.5 Patching

`patch` changes specific fields without a whole file.

```bash
# Strategic merge patch (default for built-in types): merges lists by key where defined
kubectl patch deployment web -p '{"spec":{"replicas":4}}'

kubectl patch deployment web -p \
  '{"spec":{"template":{"spec":{"containers":[{"name":"nginx","image":"nginx:1.27.1"}]}}}}'

# JSON merge patch (RFC 7386): lists are replaced entirely
kubectl patch deployment web --type=merge -p '{"spec":{"replicas":2}}'

# JSON patch (RFC 6902): explicit operations
kubectl patch deployment web --type=json \
  -p '[{"op":"replace","path":"/spec/replicas","value":3}]'
```

| Patch type | Behavior |
|---|---|
| `strategic` (default) | Kubernetes-aware merge; can add one container without replacing the list |
| `merge` | Simple JSON merge; lists are replaced |
| `json` | Precise add/remove/replace operations by path |

### 4.7.6 Shortcut mutators

```bash
kubectl scale deployment web --replicas=5
kubectl set image deployment/web nginx=nginx:1.27.1
kubectl set env deployment/web LOG_LEVEL=debug
kubectl set resources deployment/web --limits=cpu=200m,memory=256Mi
kubectl rollout restart deployment/web
```

### 4.7.7 Deleting

```bash
kubectl delete pod web-abc
kubectl delete -f web.yaml
kubectl delete deployment web
kubectl delete pods -l app=web
kubectl delete pods --all -n dev
kubectl delete deployment,svc -l app=web

# Force (dangerous: skips graceful termination; last resort for stuck Pods)
kubectl delete pod web-abc --grace-period=0 --force

# Don't wait
kubectl delete pod web-abc --wait=false
```

**Cascading:** Deleting a Deployment deletes its ReplicaSets and Pods (via `ownerReferences`). Deleting a **Pod** owned by a ReplicaSet just makes the ReplicaSet create a new one. Delete the *owner* to remove the workload.

### 4.7.8 Imperative generators (creating quickly)

```bash
kubectl run nginx --image=nginx:1.27                            # a single Pod
kubectl run tmp --rm -it --image=busybox:1.36 --restart=Never -- sh
kubectl create deployment web --image=nginx:1.27 --replicas=3
kubectl expose deployment web --port=80 --target-port=80        # ClusterIP Service
kubectl create namespace dev
kubectl create configmap app --from-literal=MODE=prod --from-file=./app.conf
kubectl create secret generic db --from-literal=password=s3cr3t
kubectl create job hello --image=busybox:1.36 -- echo hello
kubectl create cronjob tick --image=busybox:1.36 --schedule="*/5 * * * *" -- date
kubectl create serviceaccount deployer
kubectl create role reader --verb=get,list --resource=pods
```

Add `--dry-run=client -o yaml` to any of these to get a manifest instead of creating anything.

---

## 4.8 Discovering the API: `explain` and `api-resources`

```bash
kubectl api-resources                              # every kind: shortname, group, namespaced?, verbs (with -o wide)
kubectl api-resources --api-group=apps
kubectl api-resources --namespaced=false
kubectl api-resources -o wide | grep -i pods
kubectl api-versions

kubectl explain pod
kubectl explain pod.spec
kubectl explain pod.spec.containers
kubectl explain pod.spec.containers.livenessProbe
kubectl explain deployment.spec.strategy.rollingUpdate
kubectl explain deployment --recursive | less      # the entire field tree
```

`kubectl explain` reads the schema **from your cluster's own API server**, so it always matches the version you're running: no need for a web search. It is also permitted in the CKA/CKAD exams.

---

## 4.9 Inspecting and Debugging Objects

### 4.9.1 `describe`

```bash
kubectl describe pod web-abc
kubectl describe node dev-worker
kubectl describe deployment web
```

`describe` combines the object's spec/status with **recent Events** at the bottom, the most valuable clue when something is wrong (`FailedScheduling`, `ImagePullBackOff`, `Unhealthy`, `BackOff`).

### 4.9.2 Events

```bash
kubectl get events --sort-by=.lastTimestamp
kubectl get events -A --field-selector type=Warning
kubectl get events --field-selector involvedObject.name=web-abc
kubectl events --for pod/web-abc            # newer kubectl
kubectl get events -w
```

Events expire (about 1 hour by default), so check quickly.

### 4.9.3 Logs

```bash
kubectl logs web-abc
kubectl logs -f web-abc                      # follow
kubectl logs web-abc --tail=50 --since=10m --timestamps
kubectl logs web-abc -c sidecar              # a specific container
kubectl logs web-abc --all-containers
kubectl logs web-abc --previous              # the LAST crashed instance (key for CrashLoopBackOff)
kubectl logs deployment/web                  # one Pod of the Deployment
kubectl logs -l app=web --tail=20 --prefix   # all Pods matching a label
```

### 4.9.4 Exec, attach, cp, port-forward

```bash
kubectl exec web-abc -- ls /usr/share/nginx/html
kubectl exec -it web-abc -- sh               # interactive shell
kubectl exec -it web-abc -c sidecar -- sh
kubectl exec deploy/web -- env

kubectl cp web-abc:/etc/nginx/nginx.conf ./nginx.conf     # requires `tar` in the container
kubectl cp ./index.html web-abc:/usr/share/nginx/html/

kubectl port-forward pod/web-abc 8080:80
kubectl port-forward deploy/web 8080:80
kubectl port-forward svc/web 8080:80
kubectl port-forward svc/web 8080:80 --address 0.0.0.0    # reachable from other machines (careful)
```

### 4.9.5 Resource usage and debugging containers

```bash
kubectl top nodes                            # needs metrics-server
kubectl top pods --containers

# Ephemeral debug container in a running Pod (works even for minimal images)
kubectl debug -it web-abc --image=busybox:1.36 --target=nginx
# Debug a node
kubectl debug node/dev-worker -it --image=busybox:1.36
```

(Full debugging methodology is in Chapter 27.)

### 4.9.6 Permission checks

```bash
kubectl auth can-i create deployments
kubectl auth can-i delete pods -n kube-system
kubectl auth can-i --list
kubectl auth can-i get secrets --as=system:serviceaccount:default:default
```

---

## 4.10 Scripting with kubectl

```bash
# Wait for conditions instead of sleeping
kubectl wait --for=condition=Available deployment/web --timeout=90s
kubectl wait --for=condition=Ready pod -l app=web --timeout=60s
kubectl wait --for=delete pod/web-abc --timeout=60s
kubectl rollout status deployment/web --timeout=120s        # exit code non-zero on timeout/failure

# Feed names into other commands
kubectl get pods -l app=web -o name | xargs -I{} kubectl logs {} --tail=1
for p in $(kubectl get pods -o jsonpath='{.items[*].metadata.name}'); do echo "== $p"; done

# Check existence
kubectl get deployment web >/dev/null 2>&1 && echo exists || echo missing

# Idempotent "create if absent"
kubectl create namespace dev --dry-run=client -o yaml | kubectl apply -f -
```

**Exit codes:** `0` success, non-zero on error. Always use `set -e` (or check `$?`) in scripts. Prefer `-o name`, `-o jsonpath`, or `-o json | jq` to parse output. Never parse the human table format.

---

## 4.11 Working Fast: Productivity Tips

```bash
# Aliases and variables (add to ~/.bashrc or ~/.zshrc)
alias k=kubectl
export do="--dry-run=client -o yaml"        # usage: k run x --image=nginx $do
export now="--force --grace-period=0"       # usage: k delete pod x $now  (use sparingly!)

# Generate, edit, apply
k create deployment web --image=nginx:1.27 --replicas=3 $do > web.yaml

# Vim settings for YAML (~/.vimrc)
#   set expandtab tabstop=2 shiftwidth=2 autoindent
```

**kubectl plugins with krew** (install krew first: <https://krew.sigs.k8s.io/>):

```bash
kubectl krew install neat        # strip clutter from `-o yaml` output
kubectl krew install tree        # show ownership trees (Deployment → RS → Pods)
kubectl krew install ctx ns      # context/namespace switchers
kubectl krew install view-secret # decode Secrets easily

kubectl tree deployment web
kubectl get deploy web -o yaml | kubectl neat
```

**Other habits:**

- Prefer `kubectl explain` over web searches while working
- Use `-o yaml` on an existing object to learn the shape of a manifest
- Use `kubectl diff` before every `apply` in shared environments
- Tab completion + short names (`k get po,svc,deploy`)
- Keep a scratch namespace for experiments and delete it afterwards

---

## 4.12 Hands-On Lab

> All labs use the `kind-dev` cluster from Chapter 3. Verify first:
> `kubectl config current-context` → `kind-dev`, and `kubectl get nodes` → all Ready.

```bash
mkdir -p ~/k8s-course/ch04 && cd ~/k8s-course/ch04
kubectl create namespace ch04
kubectl config set-context --current --namespace=ch04
```

### Lab 4.12.1 — The imperative way

```bash
kubectl create deployment web --image=nginx:1.27 --replicas=2
kubectl get deploy,rs,pods
kubectl expose deployment web --port=80
kubectl scale deployment web --replicas=4
kubectl set image deployment/web nginx=nginx:1.27.1
kubectl rollout status deployment/web
kubectl get pods
kubectl get deployment web -o yaml | head -40
```

Now try to answer: *"What is the exact configuration of this Deployment, and where is it recorded?"* There is no file. This is the imperative problem: **no source of truth.**

```bash
kubectl delete deployment web
kubectl delete service web
```

### Lab 4.12.2 — The declarative way

**`web.yaml`**

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: web
  namespace: ch04
  labels:
    app: web
spec:
  replicas: 2
  selector:
    matchLabels:
      app: web
  template:
    metadata:
      labels:
        app: web
    spec:
      containers:
        - name: nginx
          image: nginx:1.27
          ports:
            - containerPort: 80
          resources:
            requests:
              cpu: 50m
              memory: 64Mi
            limits:
              memory: 128Mi
---
apiVersion: v1
kind: Service
metadata:
  name: web
  namespace: ch04
spec:
  selector:
    app: web
  ports:
    - port: 80
      targetPort: 80
```

```bash
kubectl apply -f web.yaml
kubectl apply -f web.yaml                 # again: "unchanged" (idempotent)
kubectl get deploy,svc,pods

# Inspect the last-applied record
kubectl apply view-last-applied deployment/web

# Change replicas to 3 in the FILE, then preview and apply
sed -i.bak 's/replicas: 2/replicas: 3/' web.yaml
kubectl diff -f web.yaml
kubectl apply -f web.yaml
kubectl get pods
```

### Lab 4.12.3 — Field removal and the three-way merge

```bash
# 1. Add an annotation and label by hand (imperatively)
kubectl annotate deployment web owner=alice
kubectl label deployment web team=platform

# 2. Add "tier: frontend" to the Deployment's labels in web.yaml and re-apply
#    (edit metadata.labels so it has app: web AND tier: frontend)
kubectl apply -f web.yaml
kubectl get deployment web --show-labels
kubectl get deployment web -o jsonpath='{.metadata.annotations.owner}'; echo
```

Observe: `team=platform` and `owner=alice` **survived**, since they were never part of your file (not "last applied"), so apply leaves them alone. Now remove something that *was* in the file:

```bash
# 3. Delete the "resources:" block (requests and limits) from web.yaml and apply
kubectl apply -f web.yaml
kubectl get deployment web -o jsonpath='{.spec.template.spec.containers[0].resources}'; echo   # {}
```

The resources were **removed** because they were in the last-applied config but missing from the new file. Restore the `resources` block in `web.yaml` and apply again.

### Lab 4.12.4 — The drift gotcha (mixing styles)

```bash
kubectl scale deployment web --replicas=6         # imperative change
kubectl get deployment web                        # 6 replicas
kubectl apply -f web.yaml                         # file says 3 replicas
kubectl get deployment web                        # back to 3: your scale was reverted!
```

Lesson: if a file is the source of truth, change the file. (When an **HorizontalPodAutoscaler** manages replicas, remove `replicas:` from the manifest, or apply will fight the autoscaler; see Chapter 15.)

### Lab 4.12.5 — YAML mistakes and how Kubernetes reports them

Create **`bad1.yaml`** (unknown field name):

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: bad1
spec:
  replica: 2              # typo: should be "replicas"
  selector:
    matchLabels: { app: bad1 }
  template:
    metadata:
      labels: { app: bad1 }
    spec:
      containers:
        - name: c
          image: nginx:1.27
```

```bash
kubectl apply -f bad1.yaml            # error: unknown field "spec.replica"
```

Create **`bad2.yaml`** (number where a string is required):

```yaml
apiVersion: v1
kind: Pod
metadata:
  name: bad2
spec:
  containers:
    - name: c
      image: busybox:1.36
      command: ["sleep", "3600"]
      env:
        - name: PORT
          value: 8080           # must be a string: "8080"
```

```bash
kubectl apply -f bad2.yaml            # error: cannot unmarshal number into ... of type string
```

Create **`bad3.yaml`** (wrong indentation; `containers` must be a list):

```yaml
apiVersion: v1
kind: Pod
metadata:
  name: bad3
spec:
  containers:
    name: c
    image: nginx:1.27
```

```bash
kubectl apply -f bad3.yaml            # error: cannot unmarshal object into ... []v1.Container
```

Fix each file and apply successfully. Then try:

```bash
kubectl apply -f bad1.yaml --dry-run=server     # validation without creating anything
kubectl explain deployment.spec | head -20      # confirm the correct field name
```

### Lab 4.12.6 — Output formats

```bash
kubectl get pods -o wide
kubectl get pods --show-labels
kubectl get pods -o name
kubectl get pods -o jsonpath='{range .items[*]}{.metadata.name}{"\t"}{.status.podIP}{"\t"}{.spec.nodeName}{"\n"}{end}'
kubectl get pods -o custom-columns=NAME:.metadata.name,NODE:.spec.nodeName,STATUS:.status.phase
kubectl get pods --sort-by=.metadata.creationTimestamp
kubectl get pods -o json | jq -r '.items[] | "\(.metadata.name) \(.status.phase)"'
kubectl get deployment web -o jsonpath='{.spec.template.spec.containers[0].image}'; echo
```

**Try:** print each node's name and CPU capacity in one line each. (Hint: `kubectl get nodes -o custom-columns=NAME:.metadata.name,CPU:.status.capacity.cpu`)

### Lab 4.12.7 — Labels and selectors

```bash
kubectl create deployment api    --image=nginx:1.27 --replicas=2
kubectl create deployment cache  --image=nginx:1.27 --replicas=1
kubectl label deployment api   tier=backend  env=staging
kubectl label deployment cache tier=backend  env=prod
kubectl label deployment web   tier=frontend env=staging --overwrite

kubectl get deploy --show-labels
kubectl get deploy -l tier=backend
kubectl get deploy -l 'tier=backend,env=staging'
kubectl get deploy -l 'env in (staging,prod)'
kubectl get deploy -l 'tier!=frontend'
kubectl get deploy -L tier,env
```

Note: labels on the **Deployment** object don't automatically apply to its Pods. Pod labels come from `spec.template.metadata.labels`.

```bash
kubectl get pods --show-labels                   # pods have app=<name> from the template
kubectl get pods -l app=api
kubectl label pod -l app=cache reviewed=true     # label Pods directly
kubectl get pods -l reviewed=true
```

**Selector experiment (how Services find Pods):** the `web` Service selects `app=web`.

```bash
kubectl get endpoints web                        # lists the Pod IPs
kubectl label pod -l app=web app=hijacked --overwrite     # steal the labels from web's Pods!
kubectl get endpoints web                        # now empty (Pods no longer match)
kubectl get pods --show-labels                   # ReplicaSet notices missing Pods and creates NEW ones
kubectl get endpoints web                        # new Pods match again
```

You just observed how the ReplicaSet and Service both work purely via label selectors. The relabeled Pods are now orphaned. Delete them: `kubectl delete pods -l app=hijacked`.

### Lab 4.12.8 — Explore with `explain` and `api-resources`

```bash
kubectl api-resources -o wide | head -20
kubectl api-resources --api-group=apps
kubectl api-resources --namespaced=false | head

kubectl explain pod.spec.containers.resources
kubectl explain deployment.spec.template.spec.containers.readinessProbe
kubectl explain service.spec.type
```

**Challenge:** without using the internet, find out what values `spec.strategy.type` can take in a Deployment and what `maxSurge` means. (`kubectl explain deployment.spec.strategy.rollingUpdate`)

### Lab 4.12.9 — Debugging toolkit

```bash
POD=$(kubectl get pod -l app=web -o name | head -1)
echo $POD

kubectl describe $POD | tail -20
kubectl logs $POD
kubectl exec $POD -- nginx -v
kubectl exec -it $POD -- sh -c 'ls /usr/share/nginx/html && cat /etc/nginx/conf.d/default.conf | head -5'

kubectl cp ${POD#pod/}:/etc/nginx/nginx.conf ./nginx.conf && head -5 nginx.conf

kubectl port-forward $POD 8080:80 &
sleep 2 && curl -sI http://localhost:8080 | head -3
kill %1

kubectl get events --sort-by=.lastTimestamp | tail
```

**Make something fail and diagnose it:**

```bash
kubectl run broken --image=nginx:doesnotexist
kubectl get pod broken                      # ErrImagePull → ImagePullBackOff
kubectl describe pod broken | tail -8       # the Events explain why
kubectl delete pod broken

kubectl run crasher --image=busybox:1.36 -- sh -c 'echo starting; exit 1'
kubectl get pod crasher -w                  # Error → CrashLoopBackOff (Ctrl+C)
kubectl logs crasher                        # "starting"
kubectl logs crasher --previous
kubectl describe pod crasher | grep -A5 "Last State"
kubectl delete pod crasher
```

### Lab 4.12.10 — Patch and edit

```bash
# Strategic merge patch
kubectl patch deployment web -p '{"spec":{"replicas":2}}'

# Patch the image (container name is required so it merges the right list item)
kubectl patch deployment web -p \
  '{"spec":{"template":{"spec":{"containers":[{"name":"nginx","image":"nginx:1.27.1"}]}}}}'
kubectl rollout status deployment/web

# JSON patch
kubectl patch deployment web --type=json -p '[{"op":"replace","path":"/spec/replicas","value":3}]'

# Interactive edit (change replicas, save, quit)
kubectl edit deployment web

# Put the cluster back to the file's state
kubectl diff -f web.yaml
kubectl apply -f web.yaml
```

### Lab 4.12.11 — Server-side apply and field ownership

```bash
kubectl apply --server-side -f web.yaml --force-conflicts
kubectl get deployment web -o yaml --show-managed-fields | sed -n '/managedFields/,/^  name:/p' | head -40
```

Look at `manager:` entries (for example `kubectl-client-side-apply`, `kubectl`, `kube-controller-manager`) and `fieldsV1:`. Each field records who owns it. (Managed fields are hidden by default in `-o yaml` to reduce noise.)

### Lab 4.12.12 — Scripting

```bash
# Wait for readiness in a script-friendly way
kubectl rollout restart deployment/web
kubectl rollout status deployment/web --timeout=90s && echo "ROLLOUT OK"
kubectl wait --for=condition=Available deployment/web --timeout=60s

# Loop over Pods
for p in $(kubectl get pods -l app=web -o name); do
  echo "== $p: $(kubectl exec $p -- nginx -v 2>&1)"
done

# Collect images in use in this namespace
kubectl get pods -o jsonpath='{range .items[*]}{.spec.containers[*].image}{"\n"}{end}' | sort | uniq -c

# Idempotent namespace creation
kubectl create namespace scratch --dry-run=client -o yaml | kubectl apply -f -
kubectl create namespace scratch --dry-run=client -o yaml | kubectl apply -f -   # no error the second time
kubectl delete namespace scratch
```

### Lab 4.12.13 — Generate manifests fast

```bash
export do="--dry-run=client -o yaml"

kubectl create deployment gen --image=nginx:1.27 --replicas=2 $do > gen-deploy.yaml
kubectl expose deployment web --port=80 --name=web2 $do > gen-svc.yaml
kubectl run tester --image=busybox:1.36 $do -- sleep 3600 > gen-pod.yaml
kubectl create configmap settings --from-literal=MODE=dev --from-literal=LEVEL=debug $do > gen-cm.yaml

ls -1 gen-*.yaml
kubectl apply -f . --dry-run=server            # validates all files in the folder (including web.yaml)
```

Remove the temporary Deployments and objects you created outside `web.yaml`.

### Lab 4.12.14 — Clean up

```bash
kubectl delete namespace ch04
kubectl config set-context --current --namespace=default
kubectl get ns
```

---

## 4.13 Best Practices

| Practice | Why |
|---|---|
| Keep manifests in Git and use `apply` | Reproducible, reviewable, auditable |
| One style per object (avoid mixing `apply` with `edit`/`scale`) | Prevents drift and surprise reverts |
| Run `kubectl diff` and `--dry-run=server` before applying to shared clusters | Catch mistakes early |
| Pin image tags; never `latest` | Reproducible deployments |
| Always set `namespace` explicitly (in YAML or `-n`) | Avoid deploying to the wrong place |
| Use recommended labels (`app.kubernetes.io/*`) | Consistent tooling and queries |
| Check context before destructive commands | Avoid wiping the wrong cluster |
| Prefer `-o name`/`jsonpath`/`jq` in scripts | Stable, machine-readable output |
| Use `kubectl wait`/`rollout status` instead of `sleep` | Reliable automation |
| Avoid `--force --grace-period=0` unless truly stuck | It can leave processes running and corrupt state |
| Use `explain` instead of guessing field names | Matches your cluster version |
| Validate YAML in editor/CI (`kubeconform`, `kubectl apply --dry-run=server`) | Catch schema errors before deploy |

---

## 4.14 Common Pitfalls and Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `error: unable to recognize "f.yaml": no matches for kind "X" in version "Y"` | Wrong `apiVersion` or CRD not installed | `kubectl api-resources \| grep -i X`; install the CRD |
| `error validating data: unknown field` | Typo or wrong nesting | `kubectl explain <path>` to confirm the field |
| `cannot unmarshal number into Go struct field ... of type string` | Unquoted number/boolean for a string field | Quote it: `"8080"`, `"true"` |
| `error converting YAML to JSON: yaml: line N: found character that cannot start any token` | Tabs or bad indentation | Use spaces; check line N |
| `Error from server (AlreadyExists)` | Used `create` on an existing object | Use `apply` |
| `Error from server (NotFound)` | Wrong name, namespace, or context | Add `-n`, check `kubectl config current-context` |
| `field is immutable` | Tried to change an immutable field (e.g., a Deployment's `spec.selector`, a Service's `clusterIP`) | Delete and recreate the object, or use a new name |
| `apply` reverts your manual changes | Mixed imperative and declarative | Change the file; use one style |
| `The connection to the server ... was refused` | Wrong/stopped cluster | Check context and Docker/cluster status |
| `Error from server (Forbidden)` | RBAC denies the action | `kubectl auth can-i ...`; adjust Roles (Chapter 17) |
| `kubectl get all` "misses" objects | `all` is a limited alias | List types explicitly: `kubectl get cm,secret,pvc,ing` |
| Namespace stuck `Terminating` | Finalizers or leftover resources | `kubectl get all -n ns`; inspect finalizers (Chapter 10) |
| Logs empty for a crashing container | Need the previous instance | `kubectl logs --previous` |
| `exec` fails: `executable file not found` | Minimal image has no shell | Use `kubectl debug` with an ephemeral container |
| `kubectl cp` fails: `tar not found` | Image lacks `tar` | Use `kubectl exec ... cat file > local`, or `debug` |
| Selector/labels mismatch (Service has no Endpoints) | Labels don't match `selector` | `kubectl get endpoints svc`; compare labels |

---

## 4.15 Exercises

### Exercise 1 — Concept check
1. What is the difference between `kubectl create -f` and `kubectl apply -f`?
2. What three inputs does `kubectl apply` compare, and where is the "last applied" one stored?
3. Why can mixing `kubectl scale` with `kubectl apply` cause surprises?
4. What is the difference between labels and annotations?
5. Which field holds *desired* state and which holds *actual* state in an object?
6. Why does `kubectl get all` not show ConfigMaps?
7. What is the difference between `--dry-run=client` and `--dry-run=server`?

### Exercise 2 — YAML repair
Fix all the problems in this manifest, and explain each fix:

```yaml
apiVersion: v1
kind: Deployment
metadata:
  name: broken-app
  labels:
    version: 1.10
    enabled: yes
spec:
  replicas: three
  selector:
    matchLabels:
      app: broken
  template:
    metadata:
      labels:
        app: brokn
    spec:
      containers:
      - name: web
        image: nginx:1.27
        env:
          - name: TIMEOUT
            value: 30
        ports:
        - containerPort: "80"
```

### Exercise 3 — Query challenge
In your cluster (all namespaces), write single commands to:
1. List all Pods that are **not** in the `Running` phase
2. Print each Pod's name and the node it runs on, sorted by node
3. Show only the image names used by Pods in `kube-system`, without duplicates
4. Find all Pods with the label `k8s-app=kube-dns`
5. Print each node's `allocatable` memory

### Exercise 4 — Declarative workflow
Write `shop.yaml` containing a Deployment `shop` (3 replicas, `nginx:1.27`), a ClusterIP Service `shop`, and a ConfigMap `shop-config` (`THEME=dark`). Apply it. Then, using **only file edits and `apply`**, (a) change replicas to 2, (b) add a label `tier: frontend` to the Pod template, (c) remove the ConfigMap from the file. Use `kubectl diff` before each step and explain which objects changed (and whether the ConfigMap was deleted by `apply`, and why or why not).

### Exercise 5 — Patch practice
Using **only** `kubectl patch` (three different patch types), (a) change replicas, (b) change the container image, (c) add an annotation `reviewed: "true"` to the Deployment, and (d) remove that annotation with a JSON patch.

### Exercise 6 — Selector surgery
Create a Deployment `blue` (2 replicas, label `color=blue`) and a Service selecting `color=blue`. Then, without changing the Service, make traffic go to a *different* set of Pods by creating a Deployment `green` and relabeling. Explain what you did and how to verify with `kubectl get endpoints`.

### Exercise 7 — Debug the failures
Deploy these and diagnose each *using only kubectl* (no guessing). Report the root cause for each:

```bash
kubectl run f1 --image=nginx:nope
kubectl run f2 --image=busybox:1.36 -- sh -c 'exit 3'
kubectl run f3 --image=nginx:1.27 --overrides='{"spec":{"containers":[{"name":"f3","image":"nginx:1.27","resources":{"requests":{"cpu":"100"}}}]}}'
kubectl run f4 --image=busybox:1.36 --overrides='{"spec":{"nodeSelector":{"disk":"nvme"}}}' -- sleep 3600
```

### Exercise 8 — Scripting
Write a script `wait-and-report.sh` that: applies a manifest passed as `$1`, waits up to 2 minutes for every Deployment in it to become Available (use `kubectl wait`), prints a table of Pod name, node, and IP, and exits non-zero (with a message) if the wait times out.

### Exercise 9 — Explore with explain
Using only `kubectl explain`, answer: (a) what values can `imagePullPolicy` take, and what is the default logic? (b) what does `terminationGracePeriodSeconds` default to? (c) what are the fields of a `readinessProbe`? (d) which fields of a Deployment's `spec` are required?

### Exercise 10 — Challenge: A safe-deploy wrapper
Write a shell function `safe_apply` that takes a file, runs `kubectl diff`, prints the diff, asks for confirmation (`y/N`), performs `apply --dry-run=server`, and only then does the real `apply` followed by `rollout status` for each Deployment in the file. Handle the case where `diff` finds no changes (exit code 0).

---

## 4.16 Exercise Solutions

<details>
<summary><strong>Solution 1 — Concept check</strong></summary>

1. `create -f` fails if the object exists (imperative); `apply -f` creates or updates and is idempotent (declarative).
2. The **last-applied configuration** (annotation `kubectl.kubernetes.io/last-applied-configuration` on the live object), the **live object**, and the **new manifest**.
3. `scale` changes the live object but not your file; the next `apply` sets `replicas` back to what the file says (if `replicas` is present in the file).
4. Labels identify/select and have restricted formats; annotations hold arbitrary non-identifying metadata and are not selectable.
5. `spec` = desired; `status` = actual (written by controllers).
6. `all` is a fixed alias for a subset of workload kinds (Pods, Services, Deployments, ReplicaSets, DaemonSets, StatefulSets, Jobs, CronJobs).
7. `client` validates locally and doesn't contact the server for persistence; `server` sends the request to the API server, which runs validation and admission and returns the result without persisting.
</details>

<details>
<summary><strong>Solution 2 — YAML repair</strong></summary>

Problems and fixes:
1. `apiVersion: v1` → `apps/v1` (Deployment is in the `apps` group)
2. Label value `1.10` becomes a float → `"1.10"`; label values must be strings
3. `enabled: yes` → `"yes"` (or `"true"`); label values must be strings and `yes` is parsed as boolean
4. `replicas: three` → `3` (integer)
5. Selector `app: broken` doesn't match Pod template label `app: brokn` (typo) → make both `app: broken`
6. `value: 30` → `"30"` (env values are strings)
7. `containerPort: "80"` → `80` (integer)

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: broken-app
  labels:
    version: "1.10"
    enabled: "yes"
spec:
  replicas: 3
  selector:
    matchLabels:
      app: broken
  template:
    metadata:
      labels:
        app: broken
    spec:
      containers:
        - name: web
          image: nginx:1.27
          env:
            - name: TIMEOUT
              value: "30"
          ports:
            - containerPort: 80
```
</details>

<details>
<summary><strong>Solution 3 — Query challenge</strong></summary>

```bash
# 1
kubectl get pods -A --field-selector status.phase!=Running
# 2
kubectl get pods -A -o custom-columns=NAME:.metadata.name,NODE:.spec.nodeName --sort-by=.spec.nodeName
# 3
kubectl get pods -n kube-system -o jsonpath='{range .items[*]}{.spec.containers[*].image}{"\n"}{end}' | tr ' ' '\n' | sort -u
# 4
kubectl get pods -A -l k8s-app=kube-dns
# 5
kubectl get nodes -o custom-columns=NAME:.metadata.name,MEM:.status.allocatable.memory
```
</details>

<details>
<summary><strong>Solution 4 — Declarative workflow</strong></summary>

After each edit run `kubectl diff -f shop.yaml` then `kubectl apply -f shop.yaml`.

- (a) Only the Deployment's `spec.replicas` changes.
- (b) Adding a label to the **Pod template** changes the template hash, so the Deployment creates a new ReplicaSet and does a rolling update (Pods are recreated).
- (c) Removing the ConfigMap from the file does **not** delete it: plain `kubectl apply` never deletes objects that disappear from a file. You must delete it explicitly (`kubectl delete cm shop-config`), or use `kubectl apply --prune` with labels/`--applyset`, or a GitOps tool that prunes. This is a very common surprise.
</details>

<details>
<summary><strong>Solution 5 — Patch practice</strong></summary>

```bash
# (a) strategic merge
kubectl patch deployment web -p '{"spec":{"replicas":3}}'
# (b) strategic merge, containers merge by name
kubectl patch deployment web -p '{"spec":{"template":{"spec":{"containers":[{"name":"nginx","image":"nginx:1.27.1"}]}}}}'
# (c) JSON merge patch
kubectl patch deployment web --type=merge -p '{"metadata":{"annotations":{"reviewed":"true"}}}'
# (d) JSON patch (note the ~1 escape if the key contains a slash; here none)
kubectl patch deployment web --type=json -p '[{"op":"remove","path":"/metadata/annotations/reviewed"}]'
```
</details>

<details>
<summary><strong>Solution 6 — Selector surgery</strong></summary>

```bash
kubectl create deployment blue --image=nginx:1.27 --replicas=2 --dry-run=client -o yaml \
  | sed 's/app: blue/color: blue/g' | kubectl apply -f -           # or write the YAML by hand with label color=blue
kubectl create service clusterip site --tcp=80:80 --dry-run=client -o yaml \
  | sed 's/app: site/color: blue/' | kubectl apply -f -
kubectl get endpoints site        # lists blue Pod IPs
```
Now create `green` Deployment with Pods labeled `color=green`. To move traffic: either patch the Service selector (`kubectl patch svc site -p '{"spec":{"selector":{"color":"green"}}}'`) — the "blue/green" switch — or relabel Pods. Verify with `kubectl get endpoints site`. (Note: the Service is the thing that decides where traffic goes, and only labels connect them.) This is exactly the blue/green pattern from Chapter 24.
</details>

<details>
<summary><strong>Solution 7 — Debug the failures</strong></summary>

- **f1:** `ErrImagePull`/`ImagePullBackOff` — the tag `nope` doesn't exist. `kubectl describe pod f1` shows `manifest unknown`.
- **f2:** `Error` → `CrashLoopBackOff` — container exits with code 3. `kubectl describe pod f2` → `Last State: Terminated, Exit Code: 3`; `kubectl logs f2 --previous`.
- **f3:** `Pending` with `FailedScheduling: ... Insufficient cpu`. The Pod requests 100 CPU cores, more than any node has. `kubectl describe pod f3` shows it in Events. Fix by lowering the request (for example `100m`).
- **f4:** `Pending` — `FailedScheduling: 0/3 nodes are available: ... node(s) didn't match Pod's node affinity/selector`. No node has label `disk=nvme`; fix by labeling a node (`kubectl label node dev-worker disk=nvme`) and watch it schedule.

Root cause lives in `kubectl describe pod <name>` → Events every time.
</details>

<details>
<summary><strong>Solution 8 — Scripting</strong></summary>

```bash
#!/usr/bin/env bash
set -euo pipefail
FILE="${1:?usage: $0 manifest.yaml}"

kubectl apply -f "$FILE"

# Get Deployment names directly from the file (requires jq)
DEPLOYS=$(kubectl create --dry-run=client -f "$FILE" -o json | jq -r 'if .kind=="List" then .items[] else . end | select(.kind=="Deployment") | .metadata.name')

for d in $DEPLOYS; do
  if ! kubectl wait --for=condition=Available "deployment/$d" --timeout=120s; then
    echo "ERROR: deployment/$d did not become Available within 2 minutes" >&2
    exit 1
  fi
done

kubectl get pods -o custom-columns=NAME:.metadata.name,NODE:.spec.nodeName,IP:.status.podIP
```
(Requires `jq`.)
</details>

<details>
<summary><strong>Solution 9 — Explore with explain</strong></summary>

```bash
kubectl explain pod.spec.containers.imagePullPolicy        # Always, Never, IfNotPresent; default Always if tag is :latest or absent, else IfNotPresent
kubectl explain pod.spec.terminationGracePeriodSeconds     # defaults to 30
kubectl explain pod.spec.containers.readinessProbe         # exec, httpGet, tcpSocket, grpc, initialDelaySeconds, periodSeconds, timeoutSeconds, successThreshold, failureThreshold ...
kubectl explain deployment.spec                            # fields marked -required-: selector, template
```
</details>

<details>
<summary><strong>Solution 10 — A safe-deploy wrapper</strong></summary>

```bash
safe_apply() {
  local f="${1:?file required}"
  kubectl diff -f "$f"
  local rc=$?
  if [ $rc -eq 0 ]; then echo "No changes."; return 0; fi
  if [ $rc -gt 1 ]; then echo "diff failed (exit $rc)" >&2; return $rc; fi

  read -r -p "Apply these changes? [y/N] " ans
  [[ "$ans" =~ ^[Yy]$ ]] || { echo "Aborted."; return 1; }

  kubectl apply -f "$f" --dry-run=server || return $?
  kubectl apply -f "$f" || return $?

  for d in $(kubectl create --dry-run=client -f "$f" -o json \
      | jq -r 'if .kind=="List" then .items[] else . end | select(.kind=="Deployment") | .metadata.name'); do
    kubectl rollout status "deployment/$d" --timeout=120s || return $?
  done
}
```
`kubectl diff` returns `0` when nothing differs, `1` when there are differences, and `>1` for errors, so handle all three.
</details>

---

## 4.17 Quick Reference Cheat Sheet

```bash
# ---------- Setup ----------
alias k=kubectl
export do="--dry-run=client -o yaml"

# ---------- Read ----------
k get po|svc|deploy|rs|ds|sts|cm|secret|ing|ns|no|pv|pvc [-A] [-n ns]
k get <type> <name> -o yaml|json|wide|name
k get <type> -l key=val | -l 'key in (a,b)' | --field-selector status.phase=Running
k get <type> --show-labels | -L key1,key2 | --sort-by=.metadata.creationTimestamp | -w
k get <type> -o jsonpath='{range .items[*]}{.metadata.name}{"\n"}{end}'
k get <type> -o custom-columns=NAME:.metadata.name,NODE:.spec.nodeName
k describe <type> <name>
k explain <type>.<field.path> [--recursive]
k api-resources [--namespaced=false] [-o wide] ; k api-versions
k get events --sort-by=.lastTimestamp

# ---------- Create / update ----------
k apply -f file|dir|url [-R] [-k dir]                 # declarative (preferred)
k apply -f f.yaml --dry-run=server ; k diff -f f.yaml
k apply --server-side -f f.yaml
k create -f f.yaml                                    # fails if exists
k run NAME --image=IMG [-- cmd args]
k create deploy NAME --image=IMG --replicas=N
k expose deploy NAME --port=80 --target-port=8080 [--type=NodePort]
k create cm|secret generic NAME --from-literal=k=v --from-file=path
k scale deploy NAME --replicas=N
k set image deploy/NAME container=IMG:tag
k set env deploy/NAME K=V ; k set resources deploy/NAME --limits=cpu=1,memory=1Gi
k label <type> NAME k=v [--overwrite] ; k label <type> NAME k-
k annotate <type> NAME k=v
k patch <type> NAME -p '{...}' [--type=merge|json]
k edit <type> NAME ; k replace -f f.yaml [--force]

# ---------- Delete ----------
k delete -f f.yaml | <type> NAME | <type> -l k=v | <type> --all
k delete pod NAME --grace-period=0 --force            # last resort

# ---------- Debug ----------
k logs [-f] POD [-c CONTAINER] [--previous] [--tail=N] [--since=10m] [-l selector --prefix]
k exec [-it] POD [-c C] -- cmd
k port-forward pod/NAME|deploy/NAME|svc/NAME LOCAL:REMOTE
k cp POD:/path ./local ; k cp ./local POD:/path
k top nodes|pods
k debug -it POD --image=busybox --target=CONTAINER
k auth can-i VERB RESOURCE [--as USER] ; k auth can-i --list

# ---------- Rollouts ----------
k rollout status|history|undo|restart deploy/NAME

# ---------- Scripting ----------
k wait --for=condition=Available deploy/NAME --timeout=90s
k wait --for=delete pod/NAME --timeout=60s
k get ... -o name | xargs ...
```

**Field-path memory aid (Pod template):** `spec.template.spec.containers[*].{name,image,ports,env,resources,readinessProbe,livenessProbe,volumeMounts}`

---

## 4.18 Chapter Summary

- **Imperative** commands are great for exploring and generating; **declarative** manifests (`kubectl apply`) are the foundation of reproducible, reviewable, Git-driven operations. Avoid mixing styles on one object.
- `kubectl apply` performs a **three-way merge** using the last-applied annotation, the live object, and your file. Fields removed from your file are removed from the cluster; fields owned by others are left alone; whole *objects* removed from a file are **not** deleted. **Server-side apply** tracks per-field ownership on the server.
- Every manifest has `apiVersion`, `kind`, `metadata`, and `spec`; `status` belongs to the system. Use `kubectl explain` and `api-resources` to get names and versions right, and watch for YAML traps (tabs, unquoted `yes`/`on`, numbers where strings are required, list vs map).
- Control output with `-o wide|yaml|json|name|jsonpath|custom-columns`, filter with **labels and field selectors**, sort with `--sort-by`, and remember `get all` isn't "all."
- **Labels** wire Kubernetes together (Services → Pods, Deployments → ReplicaSets); **annotations** carry non-identifying metadata; **namespaces** partition the cluster.
- Debug with `describe` (events!), `logs` (`--previous`), `exec`, `port-forward`, `cp`, and `debug`.
- For automation: `kubectl wait`, `rollout status`, `-o name/jsonpath/json`, proper exit-code handling, and `diff` + `--dry-run=server` before `apply`.

---

## 4.19 Self-Assessment Quiz

**1.** Which command is idempotent (safe to run repeatedly)?
A) `kubectl create -f x.yaml`  B) `kubectl apply -f x.yaml`  C) `kubectl run x`  D) `kubectl replace --force -f x.yaml`

**2.** You remove a Service from `app.yaml` and run `kubectl apply -f app.yaml`. What happens to the live Service?
A) Deleted  B) Left unchanged  C) Recreated  D) An error

**3.** Where does `apply` store the previously applied configuration (client-side apply)?

**4.** Which command shows the fields available for a Pod's `livenessProbe`?
A) `kubectl describe pod`  B) `kubectl explain pod.spec.containers.livenessProbe`  C) `kubectl get pod -o probe`  D) `kubectl help probe`

**5.** What's wrong with `env: [{name: PORT, value: 8080}]`?

**6.** Which selects Pods that have `env` equal to `prod` or `staging`?
A) `-l env=prod,staging`  B) `-l 'env in (prod,staging)'`  C) `-l env==prod||staging`  D) `--field-selector env=prod,staging`

**7.** True or false: `kubectl delete pod` on a Pod owned by a ReplicaSet permanently removes it.

**8.** A container is in `CrashLoopBackOff`. Which flag lets you see the logs of the *crashed* container instance?

**9.** What do the exit codes of `kubectl diff` mean?

**10.** Which is safer before applying to a shared cluster: `--dry-run=client` or `--dry-run=server`? Why?

<details>
<summary><strong>Answers</strong></summary>

1. **B** (`create` fails on the second run; `replace --force` deletes and recreates).
2. **B** — plain `apply` never deletes objects missing from a file (use `delete`, `--prune`/ApplySets, or GitOps pruning).
3. In the annotation `kubectl.kubernetes.io/last-applied-configuration` on the live object.
4. **B**.
5. `value` must be a string; `8080` is a number. Use `"8080"`.
6. **B**.
7. **False.** The ReplicaSet creates a replacement. Delete the owning Deployment/ReplicaSet to remove the workload.
8. `kubectl logs <pod> --previous`.
9. `0` = no differences; `1` = differences found; `>1` = an error occurred.
10. **`--dry-run=server`**, since it runs the API server's validation and admission checks (quota, policies, webhooks), which the client-side dry run cannot.
</details>

---

## 4.20 Further Reading

- kubectl reference docs: <https://kubernetes.io/docs/reference/kubectl/>
- kubectl Quick Reference (cheat sheet): <https://kubernetes.io/docs/reference/kubectl/quick-reference/>
- Managing Kubernetes Objects (imperative vs declarative): <https://kubernetes.io/docs/tasks/manage-kubernetes-objects/>
- Server-Side Apply: <https://kubernetes.io/docs/reference/using-api/server-side-apply/>
- JSONPath support: <https://kubernetes.io/docs/reference/kubectl/jsonpath/>
- Labels and Selectors: <https://kubernetes.io/docs/concepts/overview/working-with-objects/labels/>
- Recommended Labels: <https://kubernetes.io/docs/concepts/overview/working-with-objects/common-labels/>
- YAML specification (1.2): <https://yaml.org/spec/1.2.2/>
- krew plugin index: <https://krew.sigs.k8s.io/plugins/>

---

## Cleanup Checklist (before Chapter 5)

- [ ] Namespace `ch04` deleted; current context namespace set back to `default`
- [ ] `kubectl get pods -A` shows only system Pods
- [ ] `k`, `$do` alias and variable work in a new shell
- [ ] Your manifests (`web.yaml` etc.) saved in `~/k8s-course/ch04/`

**Next up → Chapter 5: Pods**
