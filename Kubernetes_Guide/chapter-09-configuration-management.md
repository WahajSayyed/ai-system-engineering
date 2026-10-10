# Chapter 9: Configuration Management (ConfigMaps and Secrets)

> **Part 2 — Core Workloads** | Estimated time: 7–9 hours | Level: Intermediate

## What you will learn

By the end of this chapter you will be able to:

- Explain why configuration must be separated from container images, and choose between args, environment variables, files, and external stores
- Create **ConfigMaps** (from literals, files, env-files, directories, and YAML) and consume them as environment variables, `envFrom`, command arguments, and volumes
- Predict **when config changes reach a running Pod** (and when they don't), and design reliable rollout and reload strategies
- Create and use **Secrets** (all the common types), and explain precisely why base64 is **not** encryption
- Apply the **Secret security model**: RBAC (including why `list` means `read`), tmpfs mounts, env-var risks, encryption at rest, and external secret managers
- Use **immutable** ConfigMaps/Secrets and versioned names for safe, auditable config changes
- Combine sources with **projected volumes**, expose Pod metadata with the **Downward API**, and wire up `imagePullSecrets`
- Debug the typical failures: `CreateContainerConfigError`, stale values, missing keys, and wrong encodings

## Prerequisites

- Chapters 1–8 completed (Pods, Deployments, labels, `kubectl`, and RBAC basics from earlier labs)
- The `kind-dev` cluster running (3 nodes)
- `jq` is useful but optional

---

## 9.1 Why Separate Configuration from Code?

The **Twelve-Factor App** rule: *"Store config in the environment."* The same container image should run unchanged in dev, staging, and production; only the **configuration** differs.

| If config is baked into the image… | If config is external… |
|---|---|
| A new image per environment | One image, promoted through environments |
| Secrets end up in image layers (readable by anyone with the image) | Secrets are injected at runtime and access-controlled |
| Changing a setting means rebuilding and redeploying | Changing a setting is a config change (often no rebuild) |
| Hard to audit what differs between environments | Config is declarative, versioned, and diffable |

### 9.1.1 Ways to give configuration to a container

| Mechanism | Best for | Updates reach a running container? |
|---|---|---|
| **Command-line args** (`args:`) | A few flags | No (needs restart) |
| **Environment variables** (literal, ConfigMap, Secret) | Simple key/value settings | **No** (fixed at container start) |
| **Files via volumes** (ConfigMap/Secret mounted) | Config files, certificates, multi-line content | **Yes, eventually** (if you don't use `subPath`) |
| **Kubernetes API at runtime** (client library) | Dynamic configuration, operators | Yes (you watch for changes) |
| **External config/secret stores** (Vault, cloud secret managers, Consul, feature-flag services) | Secrets, large/dynamic/shared config | Depends on the integration |

**Rule of thumb:** non-sensitive key/values → ConfigMap env vars; config *files* and *credentials* → mounted volumes; anything sensitive and long-lived → Secret (ideally backed by an external manager).

---

## 9.2 ConfigMaps

A **ConfigMap** stores **non-confidential** configuration as key/value pairs. Values may be short strings (`LOG_LEVEL: info`) or entire files.

- Limit: **1 MiB** per ConfigMap (etcd object size). For larger data use volumes, images, or object storage.
- Namespaced; a Pod can only reference ConfigMaps **in its own namespace**.
- Not secret: anyone who can read the ConfigMap (or exec into the Pod) can see it.

### 9.2.1 Anatomy

```yaml
apiVersion: v1
kind: ConfigMap
metadata:
  name: web-config
data:                                # UTF-8 text
  APP_MODE: "production"             # simple value (quote numbers/booleans: they must be strings)
  LOG_LEVEL: "info"
  app.properties: |                  # a whole file as a value
    greeting=Hello
    color=blue
binaryData:                          # base64-encoded binary (rarely used)
  logo.png: iVBORw0KGgo...
immutable: false                     # see Section 9.6
```

**Key rules:** keys must be alphanumerics, `-`, `_`, or `.`. Keys used as **environment variable names** should also be valid shell identifiers (letters, digits, `_`; not starting with a digit): invalid ones (like `app.properties`) are skipped by `envFrom`.

### 9.2.2 Creating ConfigMaps

```bash
# 1. From literals
kubectl create configmap app-config --from-literal=APP_MODE=production --from-literal=LOG_LEVEL=info

# 2. From a file: the file name becomes the key, the content the value
kubectl create configmap from-file --from-file=app.properties

# 3. From a file with a custom key
kubectl create configmap renamed --from-file=settings.ini=app.properties

# 4. From an env-file (KEY=VALUE per line → one key each)
kubectl create configmap from-env --from-env-file=app.env

# 5. From a directory: one key per file
kubectl create configmap from-dir --from-file=./conf-dir/

# 6. Generate YAML instead of creating directly (best for Git)
kubectl create configmap app-config --from-literal=APP_MODE=production --dry-run=client -o yaml > cm.yaml
```

> `--from-file` vs `--from-env-file`: `--from-file=app.env` stores the **whole file** as one key named `app.env`; `--from-env-file=app.env` splits it into **one key per line**.

---

## 9.3 Consuming ConfigMaps

### 9.3.1 A single key as an environment variable

```yaml
env:
  - name: MODE
    valueFrom:
      configMapKeyRef:
        name: app-config
        key: APP_MODE
        optional: false          # default; if the key/ConfigMap is missing → CreateContainerConfigError
```

### 9.3.2 All keys as environment variables (`envFrom`)

```yaml
envFrom:
  - configMapRef:
      name: app-config
    prefix: CFG_                 # optional: CFG_APP_MODE, CFG_LOG_LEVEL
```

- Keys that aren't valid env-var names are **skipped** (an event is logged)
- If two sources define the same name, **later** entries win; explicit `env:` entries override `envFrom`

### 9.3.3 In command arguments

`$(VAR)` is expanded **by Kubernetes** from the container's `env` before the process starts:

```yaml
env:
  - name: MODE
    valueFrom: { configMapKeyRef: { name: app-config, key: APP_MODE } }
command: ["sh", "-c"]
args: ["echo running in $(MODE) mode"]
```

### 9.3.4 As files (volumes)

```yaml
spec:
  containers:
    - name: app
      image: busybox:1.36
      volumeMounts:
        - name: cfg
          mountPath: /etc/config
          readOnly: true
  volumes:
    - name: cfg
      configMap:
        name: web-config
        # items:                 # optional: choose keys and rename/place files
        #   - key: app.properties
        #     path: conf/app.properties
        # defaultMode: 0644
```

Result: `/etc/config/APP_MODE`, `/etc/config/LOG_LEVEL`, `/etc/config/app.properties`, one file per key (or only the `items` you select).

**Important mount behavior**

- Mounting a volume at a directory **hides** whatever the image had there. To add a single file without hiding the directory, mount with **`subPath`**
- Each file is actually a **symlink** into a timestamped directory, so the kubelet can swap contents atomically:

```
/etc/config/APP_MODE  ->  ..data/APP_MODE
/etc/config/..data    ->  ..2026_10_02_10_15_00.123456789/
```

### 9.3.5 Do changes reach a running Pod?

| Consumption method | Updates automatically? | Notes |
|---|---|---|
| Environment variable (`env`, `envFrom`) | ❌ **No** | Restart the Pod (roll out) to pick up changes |
| Command args | ❌ No | Same |
| **Volume** (whole ConfigMap/`items`) | ✅ **Yes, eventually** | Typically within about a minute or two (kubelet sync period + cache TTL); **your app must re-read** the files (or be signaled/reloaded) |
| Volume mounted with **`subPath`** | ❌ **No** | `subPath` bind-mounts a single file; it never receives updates |
| Immutable ConfigMap | n/a | Can't change at all (see 9.6) |

**Updating the ConfigMap does not restart anything.** Deployments only roll out when the **Pod template** changes. Options to make config changes reliably take effect:

| Strategy | How | Trade-off |
|---|---|---|
| **Manual restart** | `kubectl rollout restart deployment/app` | Simple; not declarative |
| **Config hash annotation** | Put a hash of the config in the Pod template annotations; any config change changes the template → rollout (Helm: `checksum/config`) | Declarative, automatic with tooling |
| **Versioned, immutable ConfigMaps** | Name them `app-config-v7` (or content hash) and update the reference in the Deployment; Kustomize's `configMapGenerator` adds a hash suffix automatically | Clean rollouts and **instant rollback**; old versions accumulate (garbage-collect) |
| **Reloader controller** | e.g. *Stakater Reloader* watches ConfigMaps/Secrets and restarts workloads | Extra component |
| **In-app reload** | App watches the mounted file, or a sidecar sends `SIGHUP`/calls a reload endpoint | No restart, but app/sidecar must support it; risk of inconsistent state |

---

## 9.4 Secrets

A **Secret** holds small amounts of **sensitive** data: passwords, tokens, keys, certificates. It is structurally similar to a ConfigMap (limit **1 MiB**), but the platform treats it more carefully:

- Kubernetes only sends a Secret to nodes that run Pods using it
- Secret volumes are backed by **tmpfs** (memory), not written to node disk
- You can apply **stricter RBAC**, **audit logging**, and **encryption at rest** specifically to Secrets
- `kubectl get/describe` don't print values in `describe`

### 9.4.1 ⚠️ Base64 is encoding, not encryption

```bash
$ echo -n 'S3cr3t!pw' | base64
UzNjcjN0IXB3
$ echo 'UzNjcjN0IXB3' | base64 -d
S3cr3t!pw
```

Anyone who can **read** the Secret object gets the value in one command. **By default, Secrets are stored unencrypted in etcd** (base64 of the plaintext). Real protection comes from RBAC, encryption at rest, careful handling, and external secret managers: Section 9.7.

### 9.4.2 Secret types

| Type | Purpose | Required keys |
|---|---|---|
| `Opaque` (default) | Arbitrary key/value | none |
| `kubernetes.io/tls` | TLS certificate + key | `tls.crt`, `tls.key` |
| `kubernetes.io/dockerconfigjson` | Container registry credentials | `.dockerconfigjson` |
| `kubernetes.io/basic-auth` | Username/password | `username`, `password` |
| `kubernetes.io/ssh-auth` | SSH private key | `ssh-privatekey` |
| `kubernetes.io/service-account-token` | Legacy long-lived ServiceAccount token (avoid) | (system-populated) |
| `bootstrap.kubernetes.io/token` | Node bootstrap tokens | (kubeadm) |

Typed Secrets are validated for the required keys, and tools (Ingress, kubelet image pulls) rely on the types.

### 9.4.3 Creating Secrets

```bash
# Opaque from literals (quote values with special characters!)
kubectl create secret generic db-creds \
  --from-literal=username=appuser \
  --from-literal=password='S3cr3t!pw'

# From files (e.g., a key file): the file name is the key
kubectl create secret generic ssh-key --from-file=ssh-privatekey=./id_ed25519

# TLS
kubectl create secret tls site-tls --cert=tls.crt --key=tls.key

# Registry credentials
kubectl create secret docker-registry regcred \
  --docker-server=registry.example.com \
  --docker-username=bob --docker-password='pw' --docker-email=bob@example.com
```

**In YAML**, use `data` (values already base64) or the convenient **`stringData`** (plain text; the API server encodes it for you and never returns `stringData` on read):

```yaml
apiVersion: v1
kind: Secret
metadata:
  name: api-key
type: Opaque
stringData:                   # write-only convenience field
  token: "abc123"
  config.yaml: |
    endpoint: https://api.example.com
data:
  legacy: bGVnYWN5            # must be base64
```

> ⚠️ Encode with `echo -n` (no trailing newline!). `echo 'pw' | base64` includes a newline in the secret: a very common source of "wrong password" bugs.

**Never commit plain Secret manifests to Git.** Use Sealed Secrets, SOPS, or External Secrets (Section 9.7).

### 9.4.4 Consuming Secrets

```yaml
# As an environment variable
env:
  - name: DB_PASSWORD
    valueFrom:
      secretKeyRef: { name: db-creds, key: password }
# All keys
envFrom:
  - secretRef: { name: db-creds }

# As files (preferred)
volumeMounts:
  - { name: sec, mountPath: /etc/secret, readOnly: true }
volumes:
  - name: sec
    secret:
      secretName: db-creds
      defaultMode: 0400          # octal in YAML (decimal 256 in JSON); restrict permissions
      # items: [{ key: password, path: db/password }]
```

```yaml
# Registry credentials for pulling private images
spec:
  imagePullSecrets:
    - name: regcred
```

### 9.4.5 Environment variables vs mounted files for secrets

| | Env vars | Mounted files |
|---|---|---|
| Updates on rotation | ❌ never (restart needed) | ✅ yes (eventually) |
| Accidental exposure | **Higher**: appear in crash dumps, `env` output, debug endpoints, child processes, some logging frameworks, `kubectl describe pod` (shows references, not values), and process listings of the container runtime | Lower: only readable via the filesystem |
| App simplicity | Very easy | App must read a file |
| Recommendation | Acceptable for low-risk values | **Prefer files** for credentials, keys, and certificates |

### 9.4.6 Secret rotation

- With **files**, the kubelet refreshes mounted Secrets; apps that re-read the file pick up new credentials with no restart
- With **env vars**, rotate by updating the Secret and restarting Pods
- Prefer **short-lived credentials** (cloud workload identity, Vault dynamic secrets) over long-lived static ones, so there's less to rotate

---

## 9.5 Projected Volumes, the Downward API, and ServiceAccount Tokens

### 9.5.1 Projected volumes: several sources in one directory

```yaml
volumes:
  - name: all-in-one
    projected:
      sources:
        - configMap:
            name: app-config
            items: [{ key: LOG_LEVEL, path: config/log_level }]
        - secret:
            name: db-creds
            items: [{ key: username, path: secrets/username }]
        - downwardAPI:
            items:
              - { path: labels, fieldRef: { fieldPath: metadata.labels } }
              - { path: cpu_limit_m, resourceFieldRef: { containerName: app, resource: limits.cpu, divisor: 1m } }
        - serviceAccountToken:
            path: tokens/api-token
            audience: my-api
            expirationSeconds: 3600
```

### 9.5.2 The Downward API

Expose a Pod's own metadata and resource settings to its containers (no API call needed):

| Via env (`fieldRef`) | Via volume files |
|---|---|
| `metadata.name`, `metadata.namespace`, `metadata.uid`, `status.podIP`, `spec.nodeName`, `spec.serviceAccountName`, and individual `metadata.labels['key']` / `metadata.annotations['key']` | `metadata.labels` and `metadata.annotations` (whole sets) and the same fields. **Labels/annotations files update live**; env vars don't |

`resourceFieldRef` exposes `requests.*`/`limits.*` for `cpu`, `memory`, `ephemeral-storage` (use `divisor` to choose units): handy for sizing JVM heaps or worker counts from the container's limit.

### 9.5.3 ServiceAccount tokens (modern behavior)

Pods automatically get a **projected, time-limited, audience-bound** ServiceAccount token at `/var/run/secrets/kubernetes.io/serviceaccount/token` (rotated by the kubelet). Older, never-expiring token **Secrets** are no longer auto-created in current Kubernetes versions. If a workload doesn't call the Kubernetes API, disable the mount:

```yaml
spec:
  automountServiceAccountToken: false
```

(Full treatment in Chapter 17.)

---

## 9.6 Immutable ConfigMaps and Secrets

```yaml
apiVersion: v1
kind: ConfigMap
metadata:
  name: app-config-v1
immutable: true                  # data can never change; to "change" it, create a new object
data:
  LOG_LEVEL: info
```

| Benefit | Detail |
|---|---|
| **Safety** | Prevents accidental or malicious edits that would silently break every Pod using it |
| **Performance** | The kubelet **stops watching** immutable objects, reducing API server load in large clusters |
| **Auditability** | A given name always means the same content |
| **Rollback** | Combine with versioned names: `rollout undo` restores the previous config **and** image together |

You can't make an immutable object mutable again (delete and recreate). The same field exists on Secrets.

---

## 9.7 Securing Secrets

### 9.7.1 Threat model

```
 Where can a secret leak?
 ├─ Git repos, CI logs, Helm values, shell history          → never commit plaintext; use sealed/encrypted forms
 ├─ API: anyone with get/list/watch on Secrets               → tight RBAC
 ├─ etcd (and etcd backups!)                                 → encryption at rest; protect backups
 ├─ Node: tmpfs mounts, container runtime, node compromise   → least privilege; node hardening
 ├─ Pods: env dumps, logs, crash reports, debug endpoints    → prefer files; scrub logs
 ├─ Users who can create Pods (they can mount any Secret in their namespace!)  → RBAC + admission policy
 └─ ServiceAccount tokens (default)                          → disable automount when unused
```

### 9.7.2 RBAC: `list` and `watch` reveal values

Granting `get` on Secrets obviously exposes them, but so do **`list`** and **`watch`**: the list response contains each Secret's full `data`. Also, **anyone who can create a Pod in a namespace can mount any Secret there** (and read it). Treat `secrets` access and `pods/create` as highly privileged.

```yaml
# Least privilege: one named Secret, read-only
apiVersion: rbac.authorization.k8s.io/v1
kind: Role
metadata: { name: read-db-creds, namespace: prod }
rules:
  - apiGroups: [""]
    resources: ["secrets"]
    resourceNames: ["db-creds"]
    verbs: ["get"]
```

(Note `resourceNames` doesn't work with `list`/`watch` in the way you might hope; that is one more reason to avoid granting them.)

### 9.7.3 Encryption at rest

By default etcd stores Secrets in plaintext. Configure the API server with an **EncryptionConfiguration**:

```yaml
apiVersion: apiserver.config.k8s.io/v1
kind: EncryptionConfiguration
resources:
  - resources: ["secrets"]            # you can add configmaps or other resources too
    providers:
      - aescbc:                       # first provider is used to ENCRYPT
          keys:
            - name: key1
              secret: <base64-encoded 32-byte key>
      - identity: {}                  # last: lets the server still READ older unencrypted data
```

Provider options: `aescbc`, `aesgcm`, `secretbox` (static keys in a local file, so the key lives next to the data on the control plane node), and **`kms`** (v2): keys held in an external KMS (AWS KMS, GCP KMS, Azure Key Vault, Vault), which is the production-grade choice. Notes:

- **Existing Secrets stay unencrypted until rewritten:** `kubectl get secrets -A -o json | kubectl replace -f -`
- Key rotation = add the new key first, restart API servers, rewrite Secrets, then remove the old key
- Managed services (EKS, GKE, AKS) offer envelope encryption with cloud KMS: **turn it on**
- Encryption at rest protects against etcd/disk/backup theft; it does **not** stop someone with API access

### 9.7.4 External secret managers

| Approach | How it works | Notes |
|---|---|---|
| **External Secrets Operator (ESO)** | A controller syncs values from AWS Secrets Manager, GCP/Azure secret managers, Vault, etc. into native Kubernetes Secrets via `ExternalSecret` objects | Apps stay unchanged (use normal Secrets); source of truth is external; rotation synced on a refresh interval |
| **Secrets Store CSI Driver** | Mounts secrets from an external provider directly as volumes (optionally syncing to Secrets) | Secrets can bypass etcd entirely when only mounted |
| **Vault Agent / Vault Secrets Operator** | Sidecar/operator authenticates with Kubernetes identity and renders secrets or leases dynamic credentials | Dynamic, short-lived DB credentials |
| **Sealed Secrets** (Bitnami) | You commit an *encrypted* `SealedSecret`; only the in-cluster controller can decrypt it | GitOps-friendly; cluster-scoped key management |
| **SOPS** (+ age/KMS) with Flux/Argo CD | Encrypts values inside YAML files in Git | Decrypted at deploy time |
| **Workload identity** (IRSA, GKE Workload Identity, Azure Workload Identity) | Pods get cloud IAM roles; no static cloud credentials at all | Best way to access cloud APIs |

### 9.7.5 Checklist

- ✅ Don't put secrets in images, Git, `ConfigMap`s, command lines, or logs
- ✅ Enable encryption at rest (KMS where possible) and protect etcd backups
- ✅ Least-privilege RBAC; no broad `get/list/watch secrets`; restrict `pods/create`
- ✅ Prefer mounted files over env vars; `defaultMode` restrictive; `readOnly: true`
- ✅ One Secret per application/consumer; separate namespaces for separate trust levels
- ✅ Rotate regularly; prefer short-lived dynamic credentials
- ✅ Enable audit logging for Secret access (Chapter 17)
- ✅ Use `automountServiceAccountToken: false` where the API isn't needed

---

## 9.8 Configuration Patterns and Best Practices

| Practice | Why |
|---|---|
| Keep **one image** across environments; vary only config | Reproducibility and promotion |
| **Layer config** per environment with Kustomize overlays or Helm values (Chapters 22–23) | DRY, reviewable differences |
| Prefer **mounted files** for structured config; env vars for simple toggles | Files support rich formats and live updates |
| **Version and make immutable** the config tied to a release | Atomic rollouts and rollbacks |
| Trigger rollouts with a **config hash** (or generated hash-suffixed names) | Config changes can't be forgotten |
| **Fail fast on missing config**: don't set `optional: true` unless absence is truly valid | Surfaces mistakes as `CreateContainerConfigError` instead of silent misbehavior |
| **Validate** config in CI (schema, `kubeconform`, dry-run) and at app startup | Catch errors before users do |
| Keep ConfigMaps **small and purpose-specific** (per app/component) | Smaller blast radius, clearer ownership |
| Quote every value that looks like a number/boolean in `data:` | `data` values must be strings |
| Give config files **sensible defaults** inside the app | The app still runs with partial config |
| Document each key (comments in the manifest/README) | Config is an API |
| Never store secrets in ConfigMaps | ConfigMaps have no extra protection |
| Use **`kubectl diff`** before applying config | See exactly what changes |

---

## 9.9 Hands-On Lab

> Uses `kind-dev`. Create the workspace:

```bash
mkdir -p ~/k8s-course/ch09 && cd ~/k8s-course/ch09
kubectl create namespace ch09
kubectl config set-context --current --namespace=ch09
kubectl config current-context        # kind-dev
```

### Lab 9.9.1 — Create ConfigMaps every way

```bash
cat > app.properties <<'EOF'
greeting=Hello
color=blue
EOF
cat > app.env <<'EOF'
APP_MODE=staging
LOG_LEVEL=debug
EOF
mkdir -p conf-dir && echo "first" > conf-dir/one.txt && echo "second" > conf-dir/two.txt

kubectl create configmap app-config --from-literal=APP_MODE=production --from-literal=LOG_LEVEL=info
kubectl create configmap from-file   --from-file=app.properties
kubectl create configmap renamed     --from-file=settings.ini=app.properties
kubectl create configmap from-env    --from-env-file=app.env
kubectl create configmap from-dir    --from-file=./conf-dir/

kubectl get cm
for c in app-config from-file renamed from-env from-dir; do echo "=== $c"; kubectl get cm $c -o jsonpath='{.data}' | tr ',' '\n'; echo; done
kubectl describe cm from-file
```

Questions to answer: Which keys did each command produce? What is the difference between `from-file` and `from-env`?

Now the declarative form:

```bash
cat > web-config.yaml <<'EOF'
apiVersion: v1
kind: ConfigMap
metadata:
  name: web-config
data:
  APP_MODE: "production"
  MAX_CONNECTIONS: "100"
  app.properties: |
    greeting=Hello
    color=blue
EOF
kubectl apply -f web-config.yaml
kubectl get cm web-config -o yaml
```

### Lab 9.9.2 — Consume as environment variables (and break it)

**`env-demo.yaml`**

```yaml
apiVersion: v1
kind: Pod
metadata:
  name: env-demo
spec:
  restartPolicy: Never
  containers:
    - name: app
      image: busybox:1.36
      env:
        - name: MODE
          valueFrom:
            configMapKeyRef: { name: app-config, key: APP_MODE }
      envFrom:
        - configMapRef: { name: app-config }
          prefix: CFG_
        - configMapRef: { name: web-config }
      command: ["sh", "-c"]
      args: ["echo mode=$(MODE); env | sort | grep -E '^(CFG_|MODE|APP_|MAX_|app)'"]
```

```bash
kubectl apply -f env-demo.yaml
kubectl wait --for=jsonpath='{.status.phase}'=Succeeded pod/env-demo --timeout=60s
kubectl logs env-demo
```

Note: `CFG_APP_MODE`/`CFG_LOG_LEVEL` (prefixed), `APP_MODE`/`MAX_CONNECTIONS` (second ConfigMap), and **no** variable for `app.properties` (not a valid name; skipped).

**Break it: reference a missing key**

```bash
kubectl delete pod env-demo --now
kubectl run bad-env --image=busybox:1.36 --restart=Never \
  --overrides='{"spec":{"containers":[{"name":"bad-env","image":"busybox:1.36","command":["sleep","60"],"env":[{"name":"X","valueFrom":{"configMapKeyRef":{"name":"app-config","key":"NOPE"}}}]}]}}'
kubectl get pod bad-env                         # CreateContainerConfigError
kubectl describe pod bad-env | tail -5          # couldn't find key NOPE in ConfigMap ch09/app-config
kubectl delete pod bad-env --now

# optional: true makes absence acceptable
kubectl run opt-env --image=busybox:1.36 --restart=Never \
  --overrides='{"spec":{"containers":[{"name":"opt-env","image":"busybox:1.36","command":["sh","-c","echo X=[$X]; sleep 30"],"env":[{"name":"X","valueFrom":{"configMapKeyRef":{"name":"app-config","key":"NOPE","optional":true}}}]}]}}'
sleep 5; kubectl logs opt-env                   # X=[]
kubectl delete pod opt-env --now
```

### Lab 9.9.3 — Mount as files, and watch updates arrive (or not)

```bash
kubectl create configmap live-config --from-literal=message=v1
```

**`live-demo.yaml`**

```yaml
apiVersion: v1
kind: Pod
metadata:
  name: live-demo
spec:
  containers:
    - name: app
      image: busybox:1.36
      env:
        - name: MESSAGE
          valueFrom:
            configMapKeyRef: { name: live-config, key: message }
      command: ["sh", "-c"]
      args:
        - while true; do echo "$(date +%T) volume=$(cat /etc/config/message) subpath=$(cat /etc/sub/message) env=$MESSAGE"; sleep 5; done
      volumeMounts:
        - { name: cfg, mountPath: /etc/config }
        - { name: cfg, mountPath: /etc/sub/message, subPath: message }
  volumes:
    - name: cfg
      configMap:
        name: live-config
```

```bash
kubectl apply -f live-demo.yaml
kubectl wait --for=condition=Ready pod/live-demo --timeout=60s
kubectl logs live-demo --tail=2
kubectl exec live-demo -- ls -la /etc/config        # symlinks: message -> ..data/message ; ..data -> ..<timestamp>

kubectl patch configmap live-config -p '{"data":{"message":"v2"}}'
kubectl logs -f live-demo                           # watch for up to ~1–2 minutes (Ctrl+C)
```

Expected final state: `volume=v2` (updated), `subpath=v1` (never updates), `env=v1` (never updates). Compare the symlink target before/after:

```bash
kubectl exec live-demo -- ls -la /etc/config | grep '\.\.data'
kubectl delete pod live-demo --now
```

**Lesson:** only whole-volume mounts update; env vars and `subPath` need a restart.

### Lab 9.9.4 — A real config file: nginx, ConfigMap, and reloads

**`nginx-cfg.yaml`**

```yaml
apiVersion: v1
kind: ConfigMap
metadata:
  name: nginx-conf
data:
  default.conf: |
    server {
      listen 8080;
      location / {
        default_type text/plain;
        return 200 "config version 1\n";
      }
    }
---
apiVersion: apps/v1
kind: Deployment
metadata:
  name: nginx-cfg
spec:
  replicas: 1
  selector:
    matchLabels: { app: nginx-cfg }
  template:
    metadata:
      labels: { app: nginx-cfg }
    spec:
      containers:
        - name: nginx
          image: nginx:1.27
          ports: [{ containerPort: 8080 }]
          volumeMounts:
            - { name: conf, mountPath: /etc/nginx/conf.d }
      volumes:
        - name: conf
          configMap:
            name: nginx-conf
```

```bash
kubectl apply -f nginx-cfg.yaml
kubectl rollout status deployment/nginx-cfg
kubectl port-forward deploy/nginx-cfg 8081:8080 &
sleep 2; curl -s localhost:8081                              # config version 1
```

Edit the ConfigMap (change the text to `version 2`):

```bash
kubectl patch configmap nginx-conf --type=merge -p '{"data":{"default.conf":"server {\n  listen 8080;\n  location / {\n    default_type text/plain;\n    return 200 \"config version 2\\n\";\n  }\n}\n"}}'
curl -s localhost:8081                                       # still version 1: nginx hasn't re-read anything
kubectl exec deploy/nginx-cfg -- cat /etc/nginx/conf.d/default.conf | grep version     # may still say 1: wait ~1–2 min
# ... after the file shows version 2:
kubectl exec deploy/nginx-cfg -- nginx -s reload
sleep 1; curl -s localhost:8081                              # config version 2: reload picked it up, no restart
kubectl get pod -l app=nginx-cfg                             # RESTARTS 0, same Pod
```

Two separate steps are involved: (1) the **kubelet** updates the file; (2) the **application** must reload. Now the other approach, a rollout:

```bash
kill %1
kubectl patch configmap nginx-conf --type=merge -p '{"data":{"default.conf":"server {\n  listen 8080;\n  location / {\n    default_type text/plain;\n    return 200 \"config version 3\\n\";\n  }\n}\n"}}'
kubectl rollout restart deployment/nginx-cfg && kubectl rollout status deployment/nginx-cfg
kubectl port-forward deploy/nginx-cfg 8081:8080 &
sleep 2; curl -s localhost:8081; kill %1                     # config version 3: new Pod started with the new file
```

### Lab 9.9.5 — Config changes and Deployments: hash annotation and versioned names

```bash
kubectl apply -f - <<'EOF'
apiVersion: apps/v1
kind: Deployment
metadata: { name: cfg-app }
spec:
  replicas: 2
  selector: { matchLabels: { app: cfg-app } }
  template:
    metadata: { labels: { app: cfg-app } }
    spec:
      containers:
        - name: app
          image: busybox:1.36
          command: ["sh", "-c", "echo LOG_LEVEL=$LOG_LEVEL; sleep 3600"]
          envFrom:
            - configMapRef: { name: app-config }
EOF
kubectl rollout status deployment/cfg-app
kubectl exec deploy/cfg-app -- sh -c 'echo $LOG_LEVEL'               # info

kubectl patch configmap app-config -p '{"data":{"LOG_LEVEL":"debug"}}'
kubectl get pods -l app=cfg-app                                       # nothing restarted
kubectl exec deploy/cfg-app -- sh -c 'echo $LOG_LEVEL'               # still info
```

**Strategy A: config-hash annotation** (what Helm's `checksum/config` does):

```bash
HASH=$(kubectl get cm app-config -o jsonpath='{.data}' | sha256sum | cut -c1-12)
kubectl patch deployment cfg-app -p "{\"spec\":{\"template\":{\"metadata\":{\"annotations\":{\"config-hash\":\"$HASH\"}}}}}"
kubectl rollout status deployment/cfg-app
kubectl exec deploy/cfg-app -- sh -c 'echo $LOG_LEVEL'               # debug
```

**Strategy B: immutable, versioned ConfigMaps**

```bash
kubectl apply -f - <<'EOF'
apiVersion: v1
kind: ConfigMap
metadata: { name: app-config-v1 }
immutable: true
data: { LOG_LEVEL: "info" }
---
apiVersion: v1
kind: ConfigMap
metadata: { name: app-config-v2 }
immutable: true
data: { LOG_LEVEL: "trace" }
EOF

kubectl patch configmap app-config-v1 -p '{"data":{"LOG_LEVEL":"warn"}}'      # rejected: field is immutable

kubectl patch deployment cfg-app --type=json -p '[{"op":"replace","path":"/spec/template/spec/containers/0/envFrom/0/configMapRef/name","value":"app-config-v1"}]'
kubectl rollout status deployment/cfg-app; kubectl exec deploy/cfg-app -- sh -c 'echo $LOG_LEVEL'    # info
kubectl patch deployment cfg-app --type=json -p '[{"op":"replace","path":"/spec/template/spec/containers/0/envFrom/0/configMapRef/name","value":"app-config-v2"}]'
kubectl rollout status deployment/cfg-app; kubectl exec deploy/cfg-app -- sh -c 'echo $LOG_LEVEL'    # trace
kubectl rollout undo deployment/cfg-app
kubectl rollout status deployment/cfg-app; kubectl exec deploy/cfg-app -- sh -c 'echo $LOG_LEVEL'    # info again: config rolled back with the Deployment
```

### Lab 9.9.6 — Secrets: creating, encoding, decoding

```bash
kubectl create secret generic db-creds --from-literal=username=appuser --from-literal=password='S3cr3t!pw'
kubectl get secret db-creds                                # TYPE Opaque, DATA 2
kubectl describe secret db-creds                           # shows sizes, not values
kubectl get secret db-creds -o yaml | grep -A3 '^data'      # base64 values
kubectl get secret db-creds -o jsonpath='{.data.password}' | base64 -d; echo

# The newline pitfall
echo 'pw' | base64          # includes a trailing newline → cHcK
echo -n 'pw' | base64       # correct → cHc=

# stringData
cat > api-key.yaml <<'EOF'
apiVersion: v1
kind: Secret
metadata: { name: api-key }
type: Opaque
stringData:
  token: "abc123"
  config.yaml: |
    endpoint: https://api.example.com
EOF
kubectl apply -f api-key.yaml
kubectl get secret api-key -o yaml        # stringData is gone; values are in data (base64)

# TLS Secret
openssl req -x509 -nodes -newkey rsa:2048 -days 30 -keyout tls.key -out tls.crt -subj "/CN=demo.local" 2>/dev/null
kubectl create secret tls demo-tls --cert=tls.crt --key=tls.key
kubectl get secret demo-tls -o jsonpath='{.type}{"\n"}'
```

### Lab 9.9.7 — Consume Secrets: env vs files (and tmpfs)

**`secret-demo.yaml`**

```yaml
apiVersion: v1
kind: Pod
metadata:
  name: secret-demo
spec:
  containers:
    - name: app
      image: busybox:1.36
      env:
        - name: DB_USER
          valueFrom:
            secretKeyRef: { name: db-creds, key: username }
      command: ["sh", "-c", "sleep 3600"]
      volumeMounts:
        - { name: sec, mountPath: /etc/secret, readOnly: true }
  volumes:
    - name: sec
      secret:
        secretName: db-creds
        defaultMode: 0400
```

```bash
kubectl apply -f secret-demo.yaml
kubectl wait --for=condition=Ready pod/secret-demo --timeout=60s
kubectl exec secret-demo -- sh -c 'echo user=$DB_USER; ls -l /etc/secret; echo -n "password file: "; cat /etc/secret/password; echo'
kubectl exec secret-demo -- mount | grep /etc/secret      # tmpfs: held in memory, not on the node's disk
kubectl exec secret-demo -- sh -c 'env | grep -i pass || echo "(password not in env: only the user was exposed as env)"'

# Rotation: files update, env doesn't
kubectl patch secret db-creds -p '{"stringData":{"username":"rotateduser"}}'
sleep 90
kubectl exec secret-demo -- cat /etc/secret/username; echo      # rotateduser (eventually)
kubectl exec secret-demo -- sh -c 'echo $DB_USER'               # appuser: unchanged
```

### Lab 9.9.8 — Prove that "Secret" ≠ "encrypted": look inside etcd

```bash
kubectl -n kube-system exec etcd-dev-control-plane -- etcdctl \
  --endpoints=https://127.0.0.1:2379 \
  --cacert=/etc/kubernetes/pki/etcd/ca.crt \
  --cert=/etc/kubernetes/pki/etcd/server.crt \
  --key=/etc/kubernetes/pki/etcd/server.key \
  get /registry/secrets/ch09/db-creds | cat -v | head -20
```

You can read `rotateduser` (or `appuser`) and the password in plain text inside the stored object. This is why **encryption at rest**, etcd access control, and protecting etcd backups matter. (Compare with Lab 9.9.12, which encrypts them.)

### Lab 9.9.9 — RBAC: `list` reveals secrets

```bash
kubectl create serviceaccount reader
SA=system:serviceaccount:ch09:reader

kubectl create role pod-reader --verb=get,list --resource=pods
kubectl create rolebinding reader-pods --role=pod-reader --serviceaccount=ch09:reader

kubectl auth can-i get pods    --as=$SA                  # yes
kubectl auth can-i get secrets --as=$SA                  # no
kubectl get secrets --as=$SA                             # Forbidden

# Grant ONLY "list" on secrets: no "get"
kubectl create role secret-lister --verb=list --resource=secrets
kubectl create rolebinding reader-secrets --role=secret-lister --serviceaccount=ch09:reader
kubectl auth can-i get  secret/db-creds --as=$SA         # no
kubectl auth can-i list secrets         --as=$SA         # yes
kubectl get secrets -o yaml --as=$SA | grep -E 'password|username'   # the values are right there!
kubectl get secrets -o jsonpath='{.items[?(@.metadata.name=="db-creds")].data.username}' --as=$SA | base64 -d; echo
```

**Lesson:** `list` (and `watch`) return full Secret contents. Never grant them casually.

### Lab 9.9.10 — Projected volumes, Downward API, and a bound ServiceAccount token

**`projected.yaml`**

```yaml
apiVersion: v1
kind: Pod
metadata:
  name: proj-demo
  labels:
    app: proj-demo
    env: dev
spec:
  containers:
    - name: app
      image: busybox:1.36
      command: ["sleep", "3600"]
      resources:
        limits: { cpu: 500m, memory: 128Mi }
      volumeMounts:
        - { name: all, mountPath: /etc/all, readOnly: true }
  volumes:
    - name: all
      projected:
        sources:
          - configMap:
              name: app-config
              items: [{ key: LOG_LEVEL, path: config/log_level }]
          - secret:
              name: db-creds
              items: [{ key: username, path: secrets/username }]
          - downwardAPI:
              items:
                - { path: labels, fieldRef: { fieldPath: metadata.labels } }
                - { path: cpu_limit_millicores, resourceFieldRef: { containerName: app, resource: limits.cpu, divisor: 1m } }
          - serviceAccountToken:
              path: tokens/api-token
              audience: my-api
              expirationSeconds: 3600
```

```bash
kubectl apply -f projected.yaml
kubectl wait --for=condition=Ready pod/proj-demo --timeout=60s
kubectl exec proj-demo -- find /etc/all -type f -o -type l | grep -v '\.\.' | sort
kubectl exec proj-demo -- cat /etc/all/labels
kubectl exec proj-demo -- cat /etc/all/cpu_limit_millicores; echo

# Labels update live in the downwardAPI volume (within ~1 minute)
kubectl label pod proj-demo env=prod --overwrite
sleep 70; kubectl exec proj-demo -- cat /etc/all/labels

# Peek at the token's claims (audience and expiry). Ignore base64 padding warnings.
kubectl exec proj-demo -- cat /etc/all/tokens/api-token | cut -d. -f2 | tr '_-' '/+' | base64 -d 2>/dev/null; echo
```

### Lab 9.9.11 — `imagePullSecrets` plumbing

```bash
kubectl create secret docker-registry regcred \
  --docker-server=registry.example.com --docker-username=bob \
  --docker-password='pw' --docker-email=bob@example.com
kubectl get secret regcred -o jsonpath='{.type}{"\n"}'
kubectl get secret regcred -o jsonpath='{.data.\.dockerconfigjson}' | base64 -d; echo      # note: credentials are base64 (user:pass) inside

# Attach to a Pod explicitly
kubectl run priv --image=registry.example.com/team/app:1.0 \
  --overrides='{"spec":{"imagePullSecrets":[{"name":"regcred"}]}}'
kubectl get pod priv -o jsonpath='{.spec.imagePullSecrets}{"\n"}'
kubectl describe pod priv | tail -4                   # pull fails: that registry doesn't exist: we only care about the wiring
kubectl delete pod priv --now

# Attach to the ServiceAccount: every new Pod using it inherits the secret
kubectl patch serviceaccount default -p '{"imagePullSecrets":[{"name":"regcred"}]}'
kubectl run inherits --image=nginx:1.27
kubectl get pod inherits -o jsonpath='{.spec.imagePullSecrets}{"\n"}'
kubectl delete pod inherits --now
kubectl patch serviceaccount default --type=json -p '[{"op":"remove","path":"/imagePullSecrets"}]'
```

### Lab 9.9.12 — (Optional, advanced) Encryption at rest on a throwaway cluster

> This changes API server flags on a separate kind cluster, and the kubeadm patch syntax depends on your kind/Kubernetes version (kubeadm `v1beta3` uses `extraArgs` as a map; newer `v1beta4` uses a list of `name`/`value` pairs). If the cluster fails to start, check `kind create cluster --retain` logs and adjust, or just read this lab as a reference.

```bash
cd ~/k8s-course/ch09
KEY=$(head -c 32 /dev/urandom | base64)
cat > encryption-config.yaml <<EOF
apiVersion: apiserver.config.k8s.io/v1
kind: EncryptionConfiguration
resources:
  - resources: ["secrets"]
    providers:
      - aescbc:
          keys:
            - name: key1
              secret: $KEY
      - identity: {}
EOF

cat > kind-enc.yaml <<EOF
kind: Cluster
apiVersion: kind.x-k8s.io/v1alpha4
name: enc
nodes:
  - role: control-plane
    extraMounts:
      - hostPath: $PWD/encryption-config.yaml
        containerPath: /etc/kubernetes/enc/encryption-config.yaml
        readOnly: true
    kubeadmConfigPatches:
      - |
        kind: ClusterConfiguration
        apiServer:
          extraArgs:
            encryption-provider-config: /etc/kubernetes/enc/encryption-config.yaml
          extraVolumes:
            - name: enc
              hostPath: /etc/kubernetes/enc
              mountPath: /etc/kubernetes/enc
              readOnly: true
              pathType: DirectoryOrCreate
EOF

kind create cluster --config kind-enc.yaml
kubectl --context kind-enc create secret generic top-secret --from-literal=pw=hunter2
kubectl --context kind-enc -n kube-system exec etcd-enc-control-plane -- etcdctl \
  --endpoints=https://127.0.0.1:2379 \
  --cacert=/etc/kubernetes/pki/etcd/ca.crt --cert=/etc/kubernetes/pki/etcd/server.crt --key=/etc/kubernetes/pki/etcd/server.key \
  get /registry/secrets/default/top-secret | cat -v | head -5
```

Expected: the stored value starts with `k8s:enc:aescbc:v1:key1` followed by binary data, and `hunter2` is **not** visible, yet `kubectl get secret top-secret -o jsonpath='{.data.pw}' | base64 -d` still returns it (decryption is transparent to API clients). Clean up: `kind delete cluster --name enc` and `kubectl config use-context kind-dev`.

### Lab 9.9.13 — Clean up

```bash
kubectl delete namespace ch09
kubectl config set-context --current --namespace=default
```

---

## 9.10 Common Pitfalls and Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `CreateContainerConfigError` | Referenced ConfigMap/Secret or key doesn't exist (and isn't `optional`) | `kubectl describe pod` Events; create the object/key in the **same namespace** |
| Pod stuck `ContainerCreating` with `MountVolume.SetUp failed … configmap/secret not found` | Volume source missing | Create it; check name and namespace |
| Changed ConfigMap, app still uses old value | Env var, `subPath`, or app doesn't re-read the file | Restart (rollout), avoid `subPath`, add reload logic |
| Updated file not visible yet | Kubelet sync delay (≈1–2 minutes) | Wait; don't build logic depending on instant propagation |
| `envFrom` missing some keys | Keys aren't valid env names (dots/dashes) | Rename keys or mount as files |
| Config value shows as `1` instead of `true`/or error "cannot unmarshal number" | Unquoted numbers/booleans in `data:` | Quote: `"true"`, `"8080"` |
| Wrong password / auth fails with a "correct" secret | Trailing newline from `echo` when encoding; or double encoding | `echo -n`; use `stringData` or `kubectl create secret` |
| `illegal base64 data` | Non-base64 or whitespace in `data:` | Use `stringData`, or re-encode correctly |
| Mounted directory is missing the image's original files | Volume mounted over the directory | Mount individual files with `subPath` (accepting no updates), or copy defaults |
| Secret file permission denied for non-root app | `defaultMode: 0400` with a different UID | Use `fsGroup` and `0440`, or run as the owning user |
| `Forbidden` reading Secrets | RBAC | Check Role/RoleBinding (`kubectl auth can-i`) |
| `field is immutable` | ConfigMap/Secret is `immutable: true` | Create a new, versioned object and update references |
| Pod `ImagePullBackOff` with `unauthorized` | Missing/wrong `imagePullSecrets` or credentials expired | Verify Secret type `kubernetes.io/dockerconfigjson`, namespace, and attach to Pod/ServiceAccount |
| ConfigMap too large (`Too long: must have at most 1048576 bytes`) | Over 1 MiB | Split, use a volume/image/object storage |
| Secrets visible in `kubectl get pod -o yaml` (env) | `value:` used instead of `secretKeyRef` | Reference Secrets; don't inline values |
| ConfigMap changes cause unexpected restarts everywhere | Reloader/hash annotation triggers on shared ConfigMap | Split ConfigMaps by consumer |
| `kubectl apply` fails on a Secret created imperatively | Mixed management or `stringData` vs `data` conflicts | Manage consistently; recreate if necessary |

---

## 9.11 Exercises

### Exercise 1 — Concept check
1. Name three reasons not to bake configuration into images.
2. Which consumption methods update automatically in a running Pod, and which don't?
3. Why doesn't `subPath` receive ConfigMap updates?
4. Is a Secret encrypted by default? Where can its value be read in plain form?
5. Why do `list` and `watch` on Secrets matter for RBAC?
6. What does `immutable: true` buy you? Name two benefits.
7. Why are mounted files generally preferred over env vars for secrets?
8. What is `stringData` and what happens to it when you read the object back?

### Exercise 2 — Three-tier config
Create a ConfigMap `app-settings` with keys `LOG_LEVEL`, `FEATURE_X` (boolean as string), and a multi-line file `app.yaml`. Write one Pod that: reads `LOG_LEVEL` as env var `LEVEL`; loads all keys with prefix `S_` via `envFrom`; mounts only `app.yaml` (renamed to `config/app.yaml`) at `/etc/app`; and prints everything in its logs. Predict (then check) which `S_` variables exist.

### Exercise 3 — Live reload
Build a Pod whose main container prints the contents of a mounted ConfigMap file every 5 seconds, and a **sidecar** that watches the same file with `inotifywait`-like logic (use a polling loop comparing `md5sum`) and logs "CONFIG CHANGED" when it changes. Update the ConfigMap and measure how long the change takes to appear. Explain the factors that determine the delay.

### Exercise 4 — Safe config rollouts
Using a Deployment and versioned immutable ConfigMaps (`cfg-v1`, `cfg-v2`, `cfg-v3`), demonstrate: (a) a rollout to v2, (b) a rollout to v3 that is intentionally **broken** (bad value causing the app to exit), (c) detection of the stuck/failing rollout, and (d) rollback with `kubectl rollout undo`. Show the revision history and explain why the rollback restores both the image and the config.

### Exercise 5 — Secret hygiene audit
Given this manifest, list at least **six** problems and rewrite it securely:

```yaml
apiVersion: v1
kind: ConfigMap
metadata: { name: settings }
data:
  DB_PASSWORD: "hunter2"
  API_TOKEN: "ghp_123456"
---
apiVersion: v1
kind: Pod
metadata: { name: leaky }
spec:
  containers:
    - name: app
      image: myapp:latest
      env:
        - { name: DB_PASSWORD, value: "hunter2" }
      args: ["--token=ghp_123456"]
```

### Exercise 6 — Least-privilege Secret access
Create a ServiceAccount `deployer` that can: read exactly **one** Secret (`db-creds`) with `get`, but **cannot** `list` Secrets and **cannot** read any other Secret; and can create Pods. Prove with `kubectl auth can-i` and by actually running commands as the ServiceAccount. Then show how a user with `pods/create` could still read *any* Secret in the namespace by mounting it, and propose two controls that mitigate this.

### Exercise 7 — Registry credentials end to end
Create a `docker-registry` Secret for a fake registry, attach it to a dedicated ServiceAccount `puller`, run a Pod with `serviceAccountName: puller`, and show that `imagePullSecrets` is injected. Decode the `.dockerconfigjson` and explain its structure. Why is attaching pull secrets to a ServiceAccount better than adding them to every Pod spec?

### Exercise 8 — Generate and diff
Use `kubectl create configmap … --dry-run=client -o yaml` to generate a manifest in a Git-like directory, apply it, change one literal in the file, run `kubectl diff -f` to see the change, apply, and then use `kubectl rollout restart` to make the app pick up the change. Document each step and the final state.

### Exercise 9 — Encryption at rest design (analysis)
A team stores database passwords in Kubernetes Secrets on a self-managed cluster. Write an assessment covering: current exposure (etcd, backups, RBAC, env vars, Git); an improvement plan (encryption provider choice, key management, rewriting existing Secrets, rotation); and when you'd recommend moving to an external secret manager (and which pattern).

### Exercise 10 — Challenge: `config-doctor`
Write a script `config-doctor <pod> [namespace]` that, for a Pod, lists every ConfigMap and Secret it references (env, envFrom, volumes, projected sources, imagePullSecrets); checks that each exists in the namespace and that every referenced key exists (unless `optional`); flags env-var references to Secrets; flags `subPath` mounts of ConfigMaps (won't update); flags mutable ConfigMaps/Secrets; and exits non-zero if anything required is missing.

---

## 9.12 Exercise Solutions

<details>
<summary><strong>Solution 1 — Concept check</strong></summary>

1. One image can't be promoted across environments; secrets leak via image layers; every config change requires a rebuild/redeploy; hard to audit differences.
2. Updating automatically: whole-volume ConfigMap/Secret mounts (eventually; app must re-read). Not updating: env vars, `args`, and `subPath` mounts.
3. `subPath` bind-mounts a single file at container creation; it bypasses the kubelet's symlink swap that delivers updates.
4. No. By default Secrets are base64-encoded in etcd; the value is readable via the API (to anyone with access), in etcd and its backups, and inside Pods that mount it.
5. List/watch responses contain full object data, so those verbs expose all Secret values in the namespace.
6. Prevents accidental/malicious modification, reduces API server load (kubelet stops watching), gives stable content per name, and enables clean versioned rollbacks.
7. Env vars leak more easily (dumps, logs, child processes, debug endpoints) and never update; files are less exposed and can be rotated live.
8. A write-only convenience field accepting plain text that the API server encodes into `data`; it's not returned when you read the object.
</details>

<details>
<summary><strong>Solution 2 — Three-tier config</strong></summary>

```yaml
apiVersion: v1
kind: ConfigMap
metadata: { name: app-settings }
data:
  LOG_LEVEL: "info"
  FEATURE_X: "true"
  app.yaml: |
    server:
      port: 8080
---
apiVersion: v1
kind: Pod
metadata: { name: three-tier }
spec:
  restartPolicy: Never
  containers:
    - name: app
      image: busybox:1.36
      env:
        - name: LEVEL
          valueFrom: { configMapKeyRef: { name: app-settings, key: LOG_LEVEL } }
      envFrom:
        - configMapRef: { name: app-settings }
          prefix: S_
      command: ["sh", "-c", "env | sort | grep -E '^(LEVEL|S_)'; echo ---; cat /etc/app/config/app.yaml"]
      volumeMounts:
        - { name: cfg, mountPath: /etc/app, readOnly: true }
  volumes:
    - name: cfg
      configMap:
        name: app-settings
        items: [{ key: app.yaml, path: config/app.yaml }]
```
Variables: `LEVEL`, `S_LOG_LEVEL`, `S_FEATURE_X`; no `S_app.yaml` (invalid name, skipped).
</details>

<details>
<summary><strong>Solution 3 — Live reload</strong></summary>

```yaml
containers:
  - name: app
    image: busybox:1.36
    command: ["sh","-c","while true; do echo \"app sees: $(cat /etc/cfg/message)\"; sleep 5; done"]
    volumeMounts: [{ name: cfg, mountPath: /etc/cfg }]
  - name: watcher
    image: busybox:1.36
    command: ["sh","-c","last=''; while true; do now=$(md5sum /etc/cfg/message | cut -d' ' -f1); [ \"$now\" != \"$last\" ] && [ -n \"$last\" ] && echo \"CONFIG CHANGED at $(date +%T)\"; last=$now; sleep 2; done"]
    volumeMounts: [{ name: cfg, mountPath: /etc/cfg }]
volumes:
  - name: cfg
    configMap: { name: live-config }
```
Delay factors: the kubelet's periodic sync (default ~1 minute), the kubelet's ConfigMap cache TTL/watch behavior, and jitter, so expect up to roughly 1–2 minutes (plus your poll interval). Not suitable for instant propagation.
</details>

<details>
<summary><strong>Solution 4 — Safe config rollouts</strong></summary>

1. Create immutable `cfg-v1..v3`; Deployment uses `envFrom` → `cfg-v1`. Roll to v2 with `kubectl patch ... configMapRef/name` → healthy.
2. `cfg-v3` contains e.g. `MODE: crash`, with a container command that exits when `MODE=crash`: new Pods `CrashLoopBackOff`/never Ready.
3. Detect: `kubectl rollout status --timeout=60s` fails; old Pods keep serving (with `maxUnavailable: 0` and readiness probes); `kubectl get pods`; `ProgressDeadlineExceeded` after the deadline.
4. `kubectl rollout undo deployment/app`; `kubectl rollout history deployment/app`.
The rollback restores both because the **ConfigMap name is part of the Pod template**; reverting the template to the previous ReplicaSet restores the image *and* the reference to `cfg-v2`. Immutability guarantees `cfg-v2` still contains exactly what it did.
</details>

<details>
<summary><strong>Solution 5 — Secret hygiene audit</strong></summary>

Problems: (1) secrets in a **ConfigMap**; (2) plaintext in Git-bound manifests; (3) `DB_PASSWORD` inline as `value:`; (4) token on the **command line** (visible in `ps`, Pod spec, audit logs); (5) `:latest` tag; (6) no resource limits/security context; (7) ConfigMap and inline value duplicate the secret; (8) env var instead of a mounted file; (9) no `automountServiceAccountToken: false`; (10) no RBAC consideration.

```yaml
apiVersion: v1
kind: Secret                      # created out-of-band (Sealed Secrets / ESO / SOPS), not stored in Git in plaintext
metadata: { name: app-secrets }
type: Opaque
# data: managed externally
---
apiVersion: v1
kind: Pod
metadata: { name: tidy }
spec:
  automountServiceAccountToken: false
  securityContext: { runAsNonRoot: true, runAsUser: 10001, seccompProfile: { type: RuntimeDefault } }
  containers:
    - name: app
      image: myapp:1.4.2
      args: ["--token-file=/etc/secrets/api_token"]
      env:
        - name: DB_PASSWORD_FILE
          value: /etc/secrets/db_password
      resources: { requests: { cpu: 100m, memory: 128Mi }, limits: { memory: 256Mi } }
      securityContext: { allowPrivilegeEscalation: false, capabilities: { drop: ["ALL"] }, readOnlyRootFilesystem: true }
      volumeMounts: [{ name: secrets, mountPath: /etc/secrets, readOnly: true }]
  volumes:
    - name: secrets
      secret: { secretName: app-secrets, defaultMode: 0440 }
```
Also rotate the leaked credentials: anything that was committed or logged should be considered compromised.
</details>

<details>
<summary><strong>Solution 6 — Least-privilege Secret access</strong></summary>

```bash
kubectl create serviceaccount deployer
kubectl create role one-secret --verb=get --resource=secrets --resource-name=db-creds
kubectl create role pod-creator --verb=create,get,list --resource=pods
kubectl create rolebinding d1 --role=one-secret   --serviceaccount=ch09:deployer
kubectl create rolebinding d2 --role=pod-creator  --serviceaccount=ch09:deployer
SA=system:serviceaccount:ch09:deployer
kubectl auth can-i get secret/db-creds --as=$SA        # yes
kubectl auth can-i get secret/api-key  --as=$SA        # no
kubectl auth can-i list secrets        --as=$SA        # no
kubectl get secret db-creds -o name --as=$SA           # works
kubectl get secret api-key --as=$SA                    # Forbidden
```
Bypass: with `pods/create` the SA can create a Pod that mounts `api-key` and `cat`s it (`kubectl logs`, or exec if allowed). Mitigations: restrict who can create Pods (or limit with admission policy such as ValidatingAdmissionPolicy/Kyverno rules forbidding mounting Secrets not owned by the workload), use Pod Security + namespace separation per trust level, put sensitive Secrets in namespaces developers can't deploy to, or use external secret mounts tied to workload identity instead of namespace-wide Secrets.
</details>

<details>
<summary><strong>Solution 7 — Registry credentials end to end</strong></summary>

```bash
kubectl create secret docker-registry regcred --docker-server=registry.example.com --docker-username=bob --docker-password=pw
kubectl create serviceaccount puller
kubectl patch serviceaccount puller -p '{"imagePullSecrets":[{"name":"regcred"}]}'
kubectl run p --image=registry.example.com/x:1 --overrides='{"spec":{"serviceAccountName":"puller"}}'
kubectl get pod p -o jsonpath='{.spec.imagePullSecrets}'       # [{"name":"regcred"}]
kubectl get secret regcred -o jsonpath='{.data.\.dockerconfigjson}' | base64 -d
```
Structure: `{"auths":{"registry.example.com":{"username":"bob","password":"pw","auth":"<base64(user:pass)>"}}}`. Attaching to a ServiceAccount means every Pod using it gets the credentials automatically (DRY, less to forget, central rotation), instead of repeating `imagePullSecrets` in every Pod template.
</details>

<details>
<summary><strong>Solution 8 — Generate and diff</strong></summary>

```bash
mkdir -p gitlike && cd gitlike
kubectl create configmap site --from-literal=THEME=light --dry-run=client -o yaml > cm.yaml
kubectl apply -f cm.yaml
sed -i.bak 's/light/dark/' cm.yaml
kubectl diff -f cm.yaml                 # shows -THEME: light / +THEME: dark
kubectl apply -f cm.yaml
kubectl rollout restart deployment/<consumer>
kubectl rollout status deployment/<consumer>
kubectl exec deploy/<consumer> -- sh -c 'echo $THEME'    # dark
```
</details>

<details>
<summary><strong>Solution 9 — Encryption at rest design (sample)</strong></summary>

**Exposure today:** plaintext in etcd and etcd snapshots/backups; anyone with `get/list/watch secrets` (or `pods/create`) reads values; env vars leak via dumps/logs; manifests in Git may contain base64 secrets; long-lived static credentials.
**Plan:** (1) enable an EncryptionConfiguration (prefer `kms` v2 with a cloud/HSM KMS; `aescbc`/`secretbox` as a minimum, understanding that the key sits on control plane disks); (2) restart API servers, then rewrite all Secrets (`kubectl get secrets -A -o json | kubectl replace -f -`); (3) verify in etcd that values start with `k8s:enc:`; (4) rotate keys periodically (add new key first, restart, rewrite, remove old); (5) lock down RBAC and audit Secret reads; (6) secure etcd/backups; (7) move credentials from env vars to mounted files; (8) remove plaintext from Git (Sealed Secrets/SOPS).
**Move to an external manager** when you need centralized rotation/audit, dynamic short-lived credentials, multi-cluster sharing, or compliance requirements: choose ESO (sync to native Secrets, easiest adoption), Secrets Store CSI (avoid etcd), or Vault (dynamic secrets).
</details>

<details>
<summary><strong>Solution 10 — config-doctor (sketch)</strong></summary>

```bash
config-doctor() {
  local p="${1:?pod}" ns="${2:-$(kubectl config view --minify -o jsonpath='{..namespace}')}"; ns="${ns:-default}"
  local rc=0 spec; spec=$(kubectl -n "$ns" get pod "$p" -o json) || return 1

  chk() { # kind name key optional
    local kind=$1 name=$2 key=$3 opt=$4
    if ! kubectl -n "$ns" get "$kind" "$name" >/dev/null 2>&1; then
      [ "$opt" = "true" ] && echo "  (optional) missing $kind/$name" || { echo "  MISSING $kind/$name"; rc=1; }
      return
    fi
    [ -z "$key" ] && return
    if ! kubectl -n "$ns" get "$kind" "$name" -o json | jq -e --arg k "$key" '(.data // {}) + (.binaryData // {}) | has($k)' >/dev/null; then
      [ "$opt" = "true" ] && echo "  (optional) $kind/$name lacks key $key" || { echo "  MISSING KEY $key in $kind/$name"; rc=1; }
    fi
    [ "$(kubectl -n "$ns" get "$kind" "$name" -o jsonpath='{.immutable}')" = "true" ] || echo "  note: $kind/$name is mutable"
  }

  echo "== env / envFrom"
  echo "$spec" | jq -r '.spec.containers[].env[]? | select(.valueFrom.configMapKeyRef) | "configmap \(.valueFrom.configMapKeyRef.name) \(.valueFrom.configMapKeyRef.key) \(.valueFrom.configMapKeyRef.optional // false)"' | while read -r k n key o; do chk $k "$n" "$key" "$o"; done
  echo "$spec" | jq -r '.spec.containers[].env[]? | select(.valueFrom.secretKeyRef) | "secret \(.valueFrom.secretKeyRef.name) \(.valueFrom.secretKeyRef.key) \(.valueFrom.secretKeyRef.optional // false)"' | while read -r k n key o; do echo "  WARN: secret $n key $key exposed via env var"; chk $k "$n" "$key" "$o"; done
  echo "$spec" | jq -r '.spec.containers[].envFrom[]? | (if .configMapRef then "configmap \(.configMapRef.name) \(.configMapRef.optional // false)" else "secret \(.secretRef.name) \(.secretRef.optional // false)" end)' | while read -r k n o; do chk $k "$n" "" "$o"; done

  echo "== volumes"
  echo "$spec" | jq -r '.spec.volumes[]? | (.configMap // empty | "configmap \(.name) \(.optional // false)"), (.secret // empty | "secret \(.secretName) \(.optional // false)")' | while read -r k n o; do chk $k "$n" "" "$o"; done

  echo "== subPath mounts of ConfigMaps (won't receive updates)"
  for v in $(echo "$spec" | jq -r '.spec.volumes[]? | select(.configMap) | .name'); do
    echo "$spec" | jq -r --arg v "$v" '.spec.containers[].volumeMounts[]? | select(.name==$v and .subPath) | "  WARN: \(.mountPath) uses subPath"'
  done

  echo "== imagePullSecrets"
  echo "$spec" | jq -r '.spec.imagePullSecrets[]?.name' | while read -r n; do chk secret "$n" "" false; done
  return $rc
}
```
(Requires `jq`; the subshell `while` loops can't modify `rc`, so for strict exit codes collect problems into a temp file or use process substitution.)
</details>

---

## 9.13 Quick Reference Cheat Sheet

```bash
# ---------- ConfigMaps ----------
kubectl create cm NAME --from-literal=K=V --from-file=[key=]path --from-env-file=f.env
kubectl get cm NAME -o yaml ; kubectl describe cm NAME
kubectl create cm NAME --from-literal=K=V --dry-run=client -o yaml | kubectl apply -f -
kubectl patch cm NAME -p '{"data":{"K":"new"}}'

# ---------- Secrets ----------
kubectl create secret generic NAME --from-literal=K=V --from-file=key=path
kubectl create secret tls NAME --cert=tls.crt --key=tls.key
kubectl create secret docker-registry NAME --docker-server=S --docker-username=U --docker-password=P
kubectl get secret NAME -o jsonpath='{.data.KEY}' | base64 -d
echo -n 'value' | base64                              # -n!

# ---------- Make config take effect ----------
kubectl rollout restart deploy/NAME
kubectl patch deploy NAME -p '{"spec":{"template":{"metadata":{"annotations":{"config-hash":"<hash>"}}}}}'

# ---------- Debug ----------
kubectl describe pod NAME            # CreateContainerConfigError, MountVolume failures
kubectl exec POD -- env | sort ; kubectl exec POD -- ls -la /etc/config
kubectl auth can-i get|list secrets --as=system:serviceaccount:NS:SA
```

```yaml
# ---------- Consumption snippets ----------
env:
  - { name: A, valueFrom: { configMapKeyRef: { name: cm, key: k, optional: false } } }
  - { name: B, valueFrom: { secretKeyRef:    { name: sec, key: k } } }
  - { name: C, valueFrom: { fieldRef: { fieldPath: metadata.name } } }
envFrom:
  - { configMapRef: { name: cm }, prefix: CFG_ }
  - { secretRef: { name: sec } }
volumeMounts:
  - { name: cfg, mountPath: /etc/config, readOnly: true }                    # live updates
  - { name: cfg, mountPath: /etc/app/app.conf, subPath: app.conf }           # NO updates
volumes:
  - { name: cfg, configMap: { name: cm, items: [{ key: k, path: p }], defaultMode: 0644 } }
  - { name: sec, secret: { secretName: sec, defaultMode: 0400 } }
  - name: all
    projected: { sources: [ { configMap: {...} }, { secret: {...} }, { downwardAPI: {...} }, { serviceAccountToken: {...} } ] }
imagePullSecrets: [{ name: regcred }]
automountServiceAccountToken: false
```

**Limits and timings:** 1 MiB per ConfigMap/Secret · volume updates ≈ 1–2 minutes · env vars/`subPath` never update · `immutable: true` is permanent · `echo -n` when base64-encoding.

---

## 9.14 Chapter Summary

- Keep **config out of images**: one image, many environments. Choose args, env vars, mounted files, the API, or external stores by how the data is used and how it must change.
- **ConfigMaps** hold non-sensitive key/values or whole files (≤ 1 MiB). Consume them via `env`, `envFrom`, args (`$(VAR)`), or volumes.
- **Updates:** whole-volume mounts update eventually (apps must re-read); env vars and `subPath` mounts never do. Config changes **don't restart Pods**: use `rollout restart`, config-hash annotations, versioned immutable ConfigMaps, or a reloader.
- **Secrets** are structurally like ConfigMaps but handled with extra care (tmpfs, node-scoped delivery, RBAC/audit). **Base64 is not encryption**; by default Secrets are plaintext in etcd.
- **Secure them:** least-privilege RBAC (`list`/`watch`/`pods create` expose values), encryption at rest (KMS), files over env vars, short-lived credentials, external managers (ESO, CSI driver, Vault, Sealed Secrets/SOPS), and never plaintext in Git.
- **Immutable** objects with versioned names give safe, auditable, easily reversible config changes. **Projected volumes** and the **Downward API** combine and expose data; ServiceAccount tokens are now projected, bound, and expiring.
- Typical failures: `CreateContainerConfigError` (missing object/key), stale values, mis-encoded secrets (newlines), and unquoted numbers in `data:`.

---

## 9.15 Self-Assessment Quiz

**1.** You update a ConfigMap used via `envFrom`. What happens to running Pods?
A) Env vars update immediately  B) Nothing; they keep old values until restarted  C) Pods restart automatically  D) The ConfigMap update is rejected

**2.** Which mount style never receives ConfigMap updates?
A) Whole ConfigMap volume  B) `items` volume  C) `subPath` mount  D) Projected volume

**3.** What does a Pod show when it references a ConfigMap key that doesn't exist?

**4.** True or false: Kubernetes encrypts Secrets in etcd by default.

**5.** Which RBAC verb on Secrets does *not* reveal their values?
A) get  B) list  C) watch  D) none of the above (all reveal them)

**6.** What does `echo 'pw' | base64` do wrong?

**7.** What does `immutable: true` prevent, and how do you "change" such a ConfigMap?

**8.** Why mount credentials as files rather than env vars? Name two reasons.

**9.** Which Secret `type` do you use for registry credentials?

**10.** A Deployment's ConfigMap changed but Pods didn't restart. Name two ways to trigger a rollout.

**11.** Which tool pattern lets you keep encrypted secrets in Git and decrypt them only in the cluster?

**12.** What setting stops a Pod from receiving a ServiceAccount token if it never calls the API?

<details>
<summary><strong>Answers</strong></summary>

1. **B**.
2. **C**.
3. `CreateContainerConfigError` ("couldn't find key … in ConfigMap …"), unless `optional: true`.
4. **False.**
5. **D**: all three reveal values (`list`/`watch` return full objects).
6. It encodes a trailing newline into the value (use `echo -n` or `stringData`).
7. It blocks any change to `data`/`binaryData` (and reduces API load); create a new object (e.g., `-v2`) and update references.
8. Files can be rotated live; env vars leak more easily (dumps, logs, child processes) and never update.
9. `kubernetes.io/dockerconfigjson` (create with `kubectl create secret docker-registry`).
10. `kubectl rollout restart`; a config-hash annotation in the Pod template; switching to a new versioned ConfigMap name; a reloader controller.
11. Sealed Secrets (or SOPS with Flux/Argo CD).
12. `automountServiceAccountToken: false`.
</details>

---

## 9.16 Further Reading

- ConfigMaps: <https://kubernetes.io/docs/concepts/configuration/configmap/>
- Secrets: <https://kubernetes.io/docs/concepts/configuration/secret/>
- Good practices for Kubernetes Secrets: <https://kubernetes.io/docs/concepts/security/secrets-good-practices/>
- Encrypting Confidential Data at Rest: <https://kubernetes.io/docs/tasks/administer-cluster/encrypt-data/>
- Using a KMS provider for data encryption: <https://kubernetes.io/docs/tasks/administer-cluster/kms-provider/>
- Projected volumes: <https://kubernetes.io/docs/concepts/storage/projected-volumes/>
- Downward API: <https://kubernetes.io/docs/concepts/workloads/pods/downward-api/>
- Pull an image from a private registry: <https://kubernetes.io/docs/tasks/configure-pod-container/pull-image-private-registry/>
- External Secrets Operator: <https://external-secrets.io/>
- Secrets Store CSI Driver: <https://secrets-store-csi-driver.sigs.k8s.io/>
- Sealed Secrets: <https://github.com/bitnami-labs/sealed-secrets> · SOPS: <https://github.com/getsops/sops>
- The Twelve-Factor App, Config: <https://12factor.net/config>

---

## Cleanup Checklist (before Chapter 10)

- [ ] Namespace `ch09` deleted; context namespace back to `default`
- [ ] Throwaway `enc` cluster (if created) deleted; context is `kind-dev`
- [ ] Private keys/certs generated in labs (`tls.key`, etc.) are not committed anywhere
- [ ] You can state which config consumption methods update live and which don't
- [ ] Manifests saved in `~/k8s-course/ch09/`

**Next up → Chapter 10: Namespaces, Labels, Annotations, and Organization**
