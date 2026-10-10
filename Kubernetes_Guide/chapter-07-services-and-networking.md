# Chapter 7: Services and Networking Basics

> **Part 2 — Core Workloads** | Estimated time: 7–9 hours | Level: Beginner → Intermediate

## What you will learn

By the end of this chapter you will be able to:

- Explain why Pod IPs aren't enough and how a **Service** provides a stable address and load balancing
- Describe the Kubernetes networking model and follow a packet from client Pod to server Pod
- Create and use the Service types: **ClusterIP**, **NodePort**, **LoadBalancer**, **ExternalName**, and **headless**
- Understand **EndpointSlices**, readiness gating, named ports, and Services without selectors
- Use **cluster DNS** (names, search domains, `ndots`, SRV records) and know why environment-variable discovery is fragile
- Explain what **kube-proxy** does (iptables/IPVS/nftables) and inspect the rules it creates
- Understand L4 load-balancing behavior, session affinity, and traffic policies
- Expose applications outside the cluster and reach them from a local kind cluster
- Systematically debug "my Service doesn't work" problems

## Prerequisites

- Chapters 1–6 completed (Pods, labels/selectors, Deployments)
- The `kind-dev` cluster running (3 nodes: `dev-control-plane`, `dev-worker`, `dev-worker2`)

---

## 7.1 The Problem: Pods Are Ephemeral

Pods get their own IP addresses, but those IPs are unreliable as addresses:

- A Pod that's replaced (crash, rollout, node failure) gets a **new IP**
- A Deployment has **several** Pods, so which IP should a client use?
- New Pods appear (scale-up) and old ones vanish (scale-down) constantly

```
  Client ──► 10.244.1.7 ???      (Pod died; now 10.244.2.9, 10.244.1.12, 10.244.2.4 ...)
```

Clients need **one stable name/IP** that always reaches *some healthy Pod*. That's a **Service**.

---

## 7.2 What Is a Service?

A **Service** is a stable virtual endpoint (IP + DNS name + port) that load-balances traffic to a dynamic set of Pods selected by **labels**.

```
                     ┌────────────────────────────────────────┐
  Client Pod ──────► │ Service "web"                          │
  curl http://web    │ ClusterIP 10.96.45.12:80  (virtual!)   │
                     │ selector: app=web                      │
                     └───────────────┬────────────────────────┘
                                     │ picks a Ready Pod (per connection)
                  ┌──────────────────┼──────────────────┐
                  ▼                  ▼                  ▼
            Pod web-a1         Pod web-b2         Pod web-c3
            10.244.1.7:80      10.244.2.9:80      10.244.2.4:80
```

### 7.2.1 Key facts

1. A Service is **not a process or a proxy Pod**. It's an API object plus rules programmed on every node (by **kube-proxy** or the CNI). The ClusterIP is a **virtual IP**: no network interface owns it.
2. The Service's `selector` is matched against Pod **labels**. The **EndpointSlice controller** records the IPs of matching **Ready** Pods.
3. Service names are registered in **cluster DNS** (CoreDNS), so Pods can call `http://web`.
4. Services provide **L4** (TCP/UDP/SCTP) load balancing: no HTTP awareness (that's Ingress/Gateway, Chapter 8).
5. A Service and its Pods are decoupled: you can update Deployments freely, and the Service follows labels.

### 7.2.2 The four kinds of traffic in Kubernetes

| Traffic | Solved by |
|---|---|
| Container ↔ container in one Pod | `localhost` (shared network namespace) |
| Pod ↔ Pod | Flat Pod network implemented by the **CNI plugin** |
| Pod → Service | **Service** (ClusterIP + kube-proxy rules + DNS) |
| External → Service | **NodePort**, **LoadBalancer**, **Ingress/Gateway** |

### 7.2.3 The Kubernetes network model (recap)

Every CNI implementation must guarantee:

1. Every Pod has **its own IP**
2. Pods can reach **all other Pods** on any node **without NAT**
3. Node agents can reach all Pods on their node

The Pod CIDR (e.g., `10.244.0.0/16` in kind) and the **Service CIDR** (e.g., `10.96.0.0/16`) are **separate ranges**. Check yours:

```bash
kubectl get nodes -o jsonpath='{range .items[*]}{.metadata.name}{"\t"}{.spec.podCIDR}{"\n"}{end}'
kubectl get svc kubernetes -n default      # its ClusterIP is the first address of the Service CIDR
```

---

## 7.3 Defining a Service

### 7.3.1 Minimal manifest

```yaml
apiVersion: v1
kind: Service
metadata:
  name: web
spec:
  selector:            # which Pods?  (labels)
    app: web
  ports:
    - name: http       # required when more than one port
      protocol: TCP    # default
      port: 80         # the Service's port (what clients use)
      targetPort: 8080 # the container port (number or NAME)
  type: ClusterIP      # default
```

| Field | Meaning |
|---|---|
| `selector` | Pod labels to match (if omitted, no endpoints are auto-created; see 7.9) |
| `ports[].port` | Port exposed on the Service's ClusterIP |
| `ports[].targetPort` | Port on the Pods (default = `port`). May be a **named port** |
| `ports[].nodePort` | (NodePort/LoadBalancer) port on every node, 30000–32767 by default |
| `ports[].name` | Required for multi-port Services; used in DNS SRV records |
| `type` | ClusterIP, NodePort, LoadBalancer, ExternalName |

### 7.3.2 Named ports (recommended)

Decouples the Service from a specific container port number:

```yaml
# Pod template
ports:
  - name: http
    containerPort: 8080
# Service
ports:
  - port: 80
    targetPort: http      # resolved per Pod, so different Pods may even use different numbers
```

### 7.3.3 Multi-port Services

```yaml
ports:
  - name: http
    port: 80
    targetPort: http
  - name: metrics
    port: 9090
    targetPort: metrics
```

### 7.3.4 Imperative creation

```bash
kubectl expose deployment web --port=80 --target-port=8080
kubectl expose deployment web --name=web-np --type=NodePort --port=80
kubectl create service clusterip web --tcp=80:8080      # NOTE: selector app=web is assumed
kubectl create service clusterip db --clusterip=None --tcp=5432
```

---

## 7.4 Service Types

```
  ExternalName ──(DNS CNAME only)
  
  ClusterIP  ⊂  NodePort  ⊂  LoadBalancer      each builds on the previous one
  (internal)    (+ a port on every node)   (+ an external load balancer)
```

### 7.4.1 ClusterIP (default)

- Allocates a **virtual IP reachable only inside the cluster**
- The workhorse for service-to-service communication
- Access from your laptop: `kubectl port-forward svc/web 8080:80`

### 7.4.2 NodePort

```yaml
spec:
  type: NodePort
  selector: { app: web }
  ports:
    - port: 80
      targetPort: 80
      nodePort: 30080        # optional; auto-assigned from 30000–32767 if omitted
```

- Opens the same port on **every node**. Traffic to `<any-node-IP>:30080` is forwarded to a Ready Pod, **even if that node has no such Pod**
- Also creates a ClusterIP (so it's a superset of ClusterIP)
- Pros: simple, no cloud needed. Cons: awkward high ports, you must know node IPs, exposes every node, no built-in health-based node selection

```
 External client ──► NodeIP:30080 ──kube-proxy──► Service ──► any Ready Pod (any node)
```

### 7.4.3 LoadBalancer

```yaml
spec:
  type: LoadBalancer
  selector: { app: web }
  ports:
    - port: 80
      targetPort: 80
```

- On a cloud provider, the **cloud-controller-manager** provisions an external load balancer (AWS NLB/ELB, GCP LB, Azure LB) that forwards to the nodes' NodePorts. `EXTERNAL-IP` is filled in when it's ready
- Provider-specific behavior is configured via **annotations** (internal LB, TLS, health checks, etc.)
- One LB **per Service** (costly). For many HTTP apps, use **one Ingress/Gateway** instead (Chapter 8)
- **Locally** (kind/minikube without help) it stays `<pending>`. Options: `minikube tunnel`, **MetalLB**, **cloud-provider-kind**, or just `port-forward`

```
 Internet ─► Cloud LB (EXTERNAL-IP) ─► NodePort on nodes ─► kube-proxy ─► Pods
```

### 7.4.4 ExternalName

Maps a Service name to an **external DNS name** via a CNAME. No proxying, no ClusterIP.

```yaml
apiVersion: v1
kind: Service
metadata:
  name: payments-db
spec:
  type: ExternalName
  externalName: db.prod.example.com
```

`payments-db` resolves to a CNAME for `db.prod.example.com`. Use it to give an external dependency an in-cluster name (and repoint it later without changing apps).

**Caveats:** no port remapping; HTTP `Host` headers and TLS SNI/certificates will still carry the *Service* name, which can break HTTPS/virtual hosting; it's just DNS.

### 7.4.5 Headless Services (`clusterIP: None`)

```yaml
spec:
  clusterIP: None
  selector: { app: db }
  ports: [{ port: 5432 }]
```

- No virtual IP and no load balancing by kube-proxy
- DNS returns the **individual Pod IPs** (A/AAAA records for each Ready Pod)
- Used for **StatefulSets** (stable per-Pod DNS names, Chapter 12), peer discovery (databases, Kafka, etcd), and client-side load balancing

### 7.4.6 Summary

| Type | Reachable from | Typical use |
|---|---|---|
| ClusterIP | Inside cluster | Internal services |
| NodePort | Node IPs + inside | Dev/test, on-prem building block |
| LoadBalancer | Internet/VPC via cloud LB | Cloud L4 exposure |
| ExternalName | Inside cluster (DNS alias) | Alias for external services |
| Headless | Inside cluster (DNS returns Pod IPs) | StatefulSets, peer discovery |

---

## 7.5 EndpointSlices: Where the Backends Live

For a Service with a selector, the **EndpointSlice controller** creates **EndpointSlice** objects listing the Pod IPs, ports, and readiness. kube-proxy watches these to program rules.

```bash
kubectl get endpointslice -l kubernetes.io/service-name=web
kubectl get endpointslice -l kubernetes.io/service-name=web -o yaml
kubectl describe svc web              # shows "Endpoints:" (a summary)
```

```yaml
apiVersion: discovery.k8s.io/v1
kind: EndpointSlice
metadata:
  name: web-abc12
  labels:
    kubernetes.io/service-name: web
addressType: IPv4
ports:
  - name: http
    port: 80
    protocol: TCP
endpoints:
  - addresses: ["10.244.1.7"]
    conditions: { ready: true, serving: true, terminating: false }
    nodeName: dev-worker
    targetRef: { kind: Pod, name: web-6d5f7-abcde }
```

Important behaviors:

- Only **Ready** Pods receive traffic (readiness probes matter!). Terminating Pods are marked `terminating` and are removed from normal load balancing
- A slice holds up to **100 endpoints** by default; large Services get several slices (a big scalability improvement over the legacy **Endpoints** object)
- The older `Endpoints` API still exists (and `kubectl get endpoints` works) but is deprecated in newer versions and may print a warning. Prefer EndpointSlices
- `publishNotReadyAddresses: true` on a Service publishes not-ready Pods too (for peer discovery during bootstrap, e.g., some databases)

---

## 7.6 Service Discovery: DNS and Environment Variables

### 7.6.1 DNS (the way to do it)

CoreDNS (Chapter 2) gives every Service a name:

```
<service>.<namespace>.svc.<cluster-domain>     e.g.  web.shop.svc.cluster.local
```

| From where | Names that work | Notes |
|---|---|---|
| Same namespace | `web` | Short name relies on search domains |
| Another namespace | `web.shop` or `web.shop.svc` | Add the namespace |
| Anywhere (unambiguous) | `web.shop.svc.cluster.local` | Fully qualified (FQDN) |

Pods get this configuration automatically (`dnsPolicy: ClusterFirst`):

```
$ cat /etc/resolv.conf
search shop.svc.cluster.local svc.cluster.local cluster.local
nameserver 10.96.0.10
options ndots:5
```

**How `ndots:5` works:** a name with fewer than 5 dots is first tried with each search domain appended (`web.shop.svc.cluster.local`, then `web.svc.cluster.local`, …) before being tried as-is. That's why short names work, but it also means **external names** like `api.example.com` (2 dots) trigger several failing lookups first. Mitigations: use a trailing dot (`api.example.com.`), lower `ndots` in `spec.dnsConfig`, or run NodeLocal DNSCache.

**Other DNS records**

| Record | Example | Result |
|---|---|---|
| Service A/AAAA | `web.shop.svc.cluster.local` | ClusterIP (or Pod IPs for headless) |
| Service SRV | `_http._tcp.web.shop.svc.cluster.local` | Port number + host |
| Pod A | `10-244-1-7.shop.pod.cluster.local` | The Pod IP (rarely used) |
| StatefulSet Pod | `db-0.db.shop.svc.cluster.local` | Stable Pod identity via headless Service (Chapter 12) |

### 7.6.2 Environment variables (legacy, fragile)

For each Service that exists **when a Pod starts**, the kubelet injects variables like `WEB_SERVICE_HOST` and `WEB_SERVICE_PORT` (name upper-cased, dashes → underscores).

**Gotcha:** Services created *after* the Pod started are **not** injected, so order matters. Prefer DNS. (You can disable injection with `enableServiceLinks: false` in the Pod spec, which is also useful in namespaces with hundreds of Services, where the env block gets huge.)

---

## 7.7 How Traffic Flows: kube-proxy in Detail

### 7.7.1 What kube-proxy does

A DaemonSet Pod on every node watches Services and EndpointSlices and programs the node's packet-forwarding rules so that a connection to a ClusterIP is **DNAT-ed** (destination rewritten) to a chosen Pod IP.

| Mode | Mechanism | Notes |
|---|---|---|
| **iptables** | Chains of `iptables` NAT rules with random-probability selection | Common default; rule updates get slow with thousands of Services |
| **ipvs** | Kernel IP Virtual Server (hash tables) | Scales better; multiple schedulers (rr, lc, …) |
| **nftables** | `nftables` rules | Newer, more efficient replacement for iptables mode |
| **(no kube-proxy)** | CNI (e.g., Cilium eBPF) handles Services | Chapter 20 |

Check which mode your cluster uses:

```bash
kubectl -n kube-system get cm kube-proxy -o jsonpath='{.data.config\.conf}' | grep -i "mode:"
```

### 7.7.2 Following a packet (iptables mode)

```
 1. Client Pod resolves "web" → 10.96.45.12 (CoreDNS)
 2. Client sends TCP SYN to 10.96.45.12:80
 3. On the client's node, the packet hits the iptables NAT chain KUBE-SERVICES:
        match dst 10.96.45.12:80  →  jump to chain KUBE-SVC-XXXX
 4. KUBE-SVC-XXXX picks one endpoint with probabilities (1/3, 1/2, 1):
        →  jump to KUBE-SEP-YYYY  →  DNAT to 10.244.2.9:80
 5. conntrack remembers the mapping so all packets of THIS connection go to the same Pod
 6. The (now Pod-addressed) packet is routed through the CNI network to the destination node/Pod
 7. Replies are un-DNAT-ed by conntrack, so the client believes it talked to 10.96.45.12
```

Consequences:

- The ClusterIP **isn't pingable** (nothing answers ICMP for a virtual IP; only the Service's TCP/UDP/SCTP ports are forwarded)
- Load balancing is **per connection**, not per request
- The ClusterIP is only meaningful **inside** the cluster (rules exist on nodes for Pod traffic)

### 7.7.3 Load-balancing behavior and its pitfalls

| Situation | Effect | Remedy |
|---|---|---|
| Long-lived connections (HTTP/2, gRPC, database pools, WebSockets) | One connection → one Pod for its lifetime; scale-ups don't receive existing clients | L7 load balancer/mesh (Chapters 8, 21), client-side balancing with headless Service, periodic connection recycling |
| Few clients with keep-alive | Skewed distribution | Same as above |
| Rolling updates with sticky connections | Old Pods stay connected until they exit | Graceful shutdown; `Connection: close`/max-age on servers |

### 7.7.4 Session affinity

```yaml
spec:
  sessionAffinity: ClientIP
  sessionAffinityConfig:
    clientIP:
      timeoutSeconds: 10800     # default: 3 hours
```

Keeps a given **client IP** on the same Pod. Coarse (NAT'd clients look identical). For real session handling use an Ingress with cookie affinity or externalize session state.

### 7.7.5 Traffic policies

| Setting | Values | Effect |
|---|---|---|
| `externalTrafficPolicy` (NodePort/LB) | `Cluster` (default) / `Local` | `Cluster`: any node forwards to any Pod (extra hop, client IP may be SNAT-ed). `Local`: only Pods on the receiving node; **preserves client source IP**, avoids extra hop, but nodes without local Pods fail load-balancer health checks; can unbalance load |
| `internalTrafficPolicy` | `Cluster` (default) / `Local` | Restrict in-cluster traffic to node-local endpoints |
| Topology-aware routing (`trafficDistribution`, e.g. `PreferClose`, in newer versions) | Prefer same-zone endpoints | Lower latency and cross-zone cost |

---

## 7.8 Exposing Applications Externally: Options Overview

| Method | When |
|---|---|
| `kubectl port-forward` | Debugging from your laptop (works anywhere; tunnels through the API server) |
| **NodePort** | Simple/dev; bare-metal building block |
| **LoadBalancer** | Cloud L4 exposure of a single Service |
| **Ingress / Gateway API** | HTTP(S) routing for many apps behind one entry point (Chapter 8) |
| **Service mesh gateway** | Advanced traffic management (Chapter 21) |
| **hostNetwork / hostPort** | Node agents only; generally avoid |

### Reaching NodePorts and LoadBalancers on local clusters

- **kind:** nodes are Docker containers. On **Linux** you can often reach node IPs directly; on **macOS/Windows (Docker Desktop)** container IPs aren't routable from your host, so use `extraPortMappings` (Chapter 3), `port-forward`, or run `curl` from inside a node via `docker exec`.
- **LoadBalancer on kind:** use **cloud-provider-kind** or **MetalLB** to provide external IPs.
- **minikube:** `minikube service <svc> --url` and `minikube tunnel`.

---

## 7.9 Services Without Selectors (Manual Endpoints)

If a Service has **no selector**, Kubernetes creates no endpoints. You supply them yourself with an **EndpointSlice**. This lets a Service front things that aren't Pods:

- A database or API in another network/VM
- A Service in another cluster
- A gradual migration (in-cluster clients use the Service name while the backend is still outside)

```yaml
apiVersion: v1
kind: Service
metadata: { name: legacy-db }
spec:
  ports:
    - name: pg
      port: 5432
      targetPort: 5432
---
apiVersion: discovery.k8s.io/v1
kind: EndpointSlice
metadata:
  name: legacy-db-1
  labels:
    kubernetes.io/service-name: legacy-db      # links the slice to the Service
addressType: IPv4
ports:
  - name: pg
    port: 5432
    protocol: TCP
endpoints:
  - addresses: ["192.168.10.25"]
    conditions: { ready: true }
```

(Chapter 18 explains NetworkPolicy and egress controls that may need adjusting for external endpoints.)

---

## 7.10 Debugging Services: A Systematic Method

**Symptom:** *"I can't reach my Service."* Work **outward from the Pods**:

```
 1. Do Pods exist, are they Ready?
      kubectl get pods -l app=web -o wide              (READY 1/1?)
 2. Does the Service select them?
      kubectl describe svc web                         (Selector, Endpoints:)
      kubectl get endpointslice -l kubernetes.io/service-name=web
      kubectl get pods -l <exact selector> --show-labels
 3. Does the Pod answer directly (bypassing the Service)?
      kubectl port-forward pod/<pod> 8080:<containerPort>   → curl localhost:8080
      or: kubectl exec <client> -- curl http://<podIP>:<containerPort>
 4. Does the Service port map to the right targetPort/named port?
 5. Does DNS resolve?
      kubectl exec <client> -- nslookup web
 6. Does the ClusterIP work?
      kubectl exec <client> -- curl -v http://<clusterIP>:<port>
 7. Is anything blocking (NetworkPolicy, mesh policy, node firewall)? (Chapter 18)
 8. Is kube-proxy / CNI healthy on the node?
      kubectl -n kube-system get pods -o wide | grep -E "kube-proxy|kindnet|calico|cilium"
```

**Symptom → cause table**

| Symptom | Likely cause |
|---|---|
| `Endpoints: <none>` | Selector doesn't match Pod labels; Pods not Ready; Pods in another namespace |
| Connection refused | `targetPort` wrong; app listens on `127.0.0.1` only; app not started |
| Connection timeout | NetworkPolicy blocks; wrong IP/port; node/CNI problem; Pod on unreachable node |
| Works by Pod IP but not by Service name | DNS problem or wrong namespace/name |
| Works by name, fails by IP | Different Service or stale IP |
| Intermittent failures | Some Pods unhealthy but Ready (bad readiness probe); rollout in progress; one bad node |
| Works from one namespace only | Short name only resolves within its own namespace |
| `LoadBalancer` `<pending>` | No cloud-controller/LB provider in cluster |
| Client IP is wrong/NAT-ed | `externalTrafficPolicy: Cluster`; use `Local` or proxy-protocol/`X-Forwarded-For` |

**A handy debug Pod:**

```bash
kubectl run netshoot --rm -it --restart=Never --image=nicolaka/netshoot -- bash
# tools inside: curl, dig, nslookup, ping, traceroute, tcpdump, ss, iperf3 ...
```

---

## 7.11 Best Practices

| Practice | Why |
|---|---|
| Use **DNS names**, never hard-coded IPs or env-var discovery | IPs change; env vars are order-dependent |
| Use **named ports** | Decouple Service from container port numbers |
| Always define **readiness probes** | Only Ready Pods get traffic |
| Keep **selectors specific and stable** | Avoid accidental matches |
| Prefer **ClusterIP + Ingress/Gateway** over many LoadBalancers | Cost and manageability |
| Use `externalTrafficPolicy: Local` when client IP matters (and understand the trade-offs) | Preserve source IP |
| Handle **long-lived connections** deliberately | L4 balancing is per connection |
| Give Services and ports meaningful **names** | Clear DNS SRV records, logs, and policies |
| Use **fully qualified names** (`svc.ns.svc.cluster.local`) for cross-namespace calls in configs | Explicit and unambiguous |
| Disable `enableServiceLinks` in large namespaces | Avoid giant env blocks |
| Check `EndpointSlices`, not just the Service, when debugging | Shows what the Service actually routes to |

---

## 7.12 Hands-On Lab

> Uses `kind-dev`. Start clean:

```bash
mkdir -p ~/k8s-course/ch07 && cd ~/k8s-course/ch07
kubectl create namespace ch07
kubectl config set-context --current --namespace=ch07
kubectl config current-context           # kind-dev
```

### Lab 7.12.1 — A backend that identifies itself, plus a client Pod

**`web.yaml`**

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: web
spec:
  replicas: 3
  selector:
    matchLabels: { app: web }
  template:
    metadata:
      labels: { app: web }
    spec:
      containers:
        - name: nginx
          image: nginx:1.27
          command: ["sh", "-c"]
          args:
            - echo "hello from $POD_NAME" > /usr/share/nginx/html/index.html; exec nginx -g 'daemon off;'
          env:
            - name: POD_NAME
              valueFrom: { fieldRef: { fieldPath: metadata.name } }
          ports:
            - name: http
              containerPort: 80
          readinessProbe:
            httpGet: { path: /, port: http }
            periodSeconds: 2
```

```bash
kubectl apply -f web.yaml
kubectl rollout status deployment/web
kubectl get pods -l app=web -o wide

# A long-lived client Pod we will exec into
kubectl run client --image=curlimages/curl --restart=Never --command -- sleep 86400
kubectl wait --for=condition=Ready pod/client --timeout=60s

# Talk directly to a Pod IP (works, but fragile)
POD_IP=$(kubectl get pod -l app=web -o jsonpath='{.items[0].status.podIP}')
kubectl exec client -- curl -s http://$POD_IP
```

### Lab 7.12.2 — ClusterIP Service and load balancing

**`svc.yaml`**

```yaml
apiVersion: v1
kind: Service
metadata:
  name: web
spec:
  selector:
    app: web
  ports:
    - name: http
      port: 80
      targetPort: http        # the named container port
```

```bash
kubectl apply -f svc.yaml
kubectl get svc web -o wide                       # note the CLUSTER-IP
kubectl describe svc web                          # Endpoints: three Pod IPs
kubectl get endpointslice -l kubernetes.io/service-name=web
kubectl get pods -l app=web -o wide               # compare the IPs

# Load balancing: 15 separate connections
kubectl exec client -- sh -c 'for i in $(seq 1 15); do curl -s http://web; done | sort | uniq -c'
```

Expected: roughly even counts across the three Pod names.

**The Service IP is virtual: it doesn't answer ping.**

```bash
CIP=$(kubectl get svc web -o jsonpath='{.spec.clusterIP}')
kubectl exec client -- curl -s http://$CIP
kubectl exec client -- ping -c 2 -W 2 $CIP        # 100% packet loss: expected!
```

**Watch the endpoints follow the Pods**

```bash
kubectl get endpointslice -l kubernetes.io/service-name=web -w &
kubectl scale deployment web --replicas=5
sleep 10
kubectl scale deployment web --replicas=3
sleep 5; kill %1
```

### Lab 7.12.3 — DNS names, search domains, and namespaces

```bash
kubectl exec client -- cat /etc/resolv.conf
kubectl exec client -- nslookup web
kubectl exec client -- nslookup web.ch07
kubectl exec client -- nslookup web.ch07.svc.cluster.local
kubectl exec client -- curl -s http://web.ch07.svc.cluster.local

# SRV record for the named port (if your nslookup supports -type)
kubectl exec client -- nslookup -type=SRV _http._tcp.web.ch07.svc.cluster.local
```

**Cross-namespace access**

```bash
kubectl create namespace other
kubectl run -n other x --rm -it --restart=Never --image=curlimages/curl -- curl -s -m 3 http://web
# fails: could not resolve host: "web" only resolves within its own namespace
kubectl run -n other x --rm -it --restart=Never --image=curlimages/curl -- curl -s http://web.ch07
# works
kubectl delete namespace other
```

**CoreDNS itself**

```bash
kubectl -n kube-system get deploy,svc -l k8s-app=kube-dns
kubectl -n kube-system get cm coredns -o jsonpath='{.data.Corefile}'; echo
kubectl exec client -- nslookup kubernetes.default
```

### Lab 7.12.4 — Environment-variable discovery (and why it's fragile)

```bash
kubectl run envcheck --image=busybox:1.36 --restart=Never -- sleep 3600
kubectl wait --for=condition=Ready pod/envcheck --timeout=60s
kubectl exec envcheck -- env | grep -i '^WEB_' | sort         # injected: the Service existed at start

# Create a NEW Service afterwards
kubectl expose deployment web --name=late --port=80 --target-port=http
kubectl exec envcheck -- env | grep -i '^LATE_'               # nothing: too late for this Pod

kubectl run envcheck2 --image=busybox:1.36 --restart=Never -- sleep 3600
kubectl wait --for=condition=Ready pod/envcheck2 --timeout=60s
kubectl exec envcheck2 -- env | grep -i '^LATE_'              # now present
kubectl delete pod envcheck envcheck2 --now
kubectl delete svc late
```

### Lab 7.12.5 — Breaking a Service on purpose (three ways)

**(a) Selector typo → no endpoints**

```bash
kubectl patch svc web -p '{"spec":{"selector":{"app":"wbe"}}}'
kubectl describe svc web | grep -E "Selector|Endpoints"       # Endpoints: <none>
kubectl exec client -- curl -s -m 3 -o /dev/null -w "%{http_code} exit=%{exitcode}\n" http://web || true
kubectl patch svc web -p '{"spec":{"selector":{"app":"web"}}}'
```

**(b) Wrong `targetPort` → endpoints exist, but nothing listens**

```bash
kubectl patch svc web --type=json -p '[{"op":"replace","path":"/spec/ports/0/targetPort","value":8080}]'
kubectl get endpointslice -l kubernetes.io/service-name=web         # endpoints listed with port 8080
kubectl exec client -- curl -s -m 3 http://web; echo "exit=$?"      # connection refused (7)
kubectl patch svc web --type=json -p '[{"op":"replace","path":"/spec/ports/0/targetPort","value":"http"}]'
```

**(c) Readiness gating → Pod silently removed from the Service**

```bash
P=$(kubectl get pod -l app=web -o name | head -1)
kubectl exec $P -- mv /usr/share/nginx/html/index.html /tmp/index.html    # nginx now returns 403 for /
sleep 6
kubectl get pods -l app=web                                # one Pod is 0/1 Ready
kubectl get endpointslice -l kubernetes.io/service-name=web -o jsonpath='{range .items[0].endpoints[*]}{.addresses[0]}{" ready="}{.conditions.ready}{"\n"}{end}'
kubectl exec client -- sh -c 'for i in $(seq 1 12); do curl -s http://web; done | sort | uniq -c'   # only 2 Pods answer
kubectl exec $P -- mv /tmp/index.html /usr/share/nginx/html/index.html
sleep 6; kubectl get pods -l app=web                        # back to 3/3 Ready
```

### Lab 7.12.6 — NodePort

```bash
kubectl expose deployment web --name=web-np --type=NodePort --port=80 --target-port=http
kubectl get svc web-np                                      # PORT(S) 80:3xxxx/TCP
NODEPORT=$(kubectl get svc web-np -o jsonpath='{.spec.ports[0].nodePort}')
kubectl get nodes -o wide                                   # INTERNAL-IPs

for n in dev-control-plane dev-worker dev-worker2; do
  IP=$(kubectl get node $n -o jsonpath='{.status.addresses[?(@.type=="InternalIP")].address}')
  echo "== via $n ($IP:$NODEPORT)"
  docker exec dev-control-plane curl -s -m 3 http://$IP:$NODEPORT
done
```

Every node answers, including nodes that may not run a `web` Pod. (On Linux you can also `curl http://<node-ip>:$NODEPORT` directly from your host.)

Fixed node port and the reserved range:

```bash
kubectl patch svc web-np --type=json -p '[{"op":"replace","path":"/spec/ports/0/nodePort","value":30080}]'
kubectl patch svc web-np --type=json -p '[{"op":"replace","path":"/spec/ports/0/nodePort","value":8080}]'   # rejected: outside 30000–32767
```

### Lab 7.12.7 — LoadBalancer (pending) and optional cloud-provider-kind

```bash
kubectl expose deployment web --name=web-lb --type=LoadBalancer --port=80 --target-port=http
kubectl get svc web-lb                                      # EXTERNAL-IP: <pending>
kubectl describe svc web-lb | tail -5                       # no events: nothing is provisioning a load balancer
```

**Optional:** provide an implementation. `cloud-provider-kind` is a small tool from the kind project that watches for `LoadBalancer` Services and creates a load-balancer container for each. Install it (see the project's README for the current instructions; for example `go install sigs.k8s.io/cloud-provider-kind@latest` or a release binary), then run it in **a separate terminal** and leave it running:

```bash
sudo cloud-provider-kind          # keep running
# back in your main terminal, after ~30s:
kubectl get svc web-lb            # EXTERNAL-IP assigned
```

How you then reach the external IP depends on your OS (direct on Linux; check the tool's docs for macOS/Windows). **MetalLB** is the alternative for a more production-like setup. Clean up the LoadBalancer Service afterwards: `kubectl delete svc web-lb`.

### Lab 7.12.8 — Headless Service and DNS returning Pod IPs

**`headless.yaml`**

```yaml
apiVersion: v1
kind: Service
metadata:
  name: web-headless
spec:
  clusterIP: None
  selector:
    app: web
  ports:
    - port: 80
      targetPort: http
```

```bash
kubectl apply -f headless.yaml
kubectl get svc web web-headless                            # web-headless has CLUSTER-IP "None"
kubectl exec client -- nslookup web-headless                # multiple A records: the Pod IPs
kubectl exec client -- nslookup web                         # a single A record: the ClusterIP
kubectl get pods -l app=web -o wide                         # compare Pod IPs
```

Scale the Deployment to 5 and repeat the `nslookup`: the DNS answer follows the Ready Pods. Scale back to 3 afterwards.

### Lab 7.12.9 — ExternalName

```bash
kubectl create service externalname ext --external-name=example.com
kubectl get svc ext
kubectl exec client -- nslookup ext                         # canonical name = example.com
kubectl delete svc ext
```

Discuss: what would happen with `curl http://ext` and HTTPS? (The `Host` header would say `ext`, and a TLS certificate for `example.com` wouldn't match the name `ext`.)

### Lab 7.12.10 — A Service without a selector

```bash
kubectl run legacy --image=nginx:1.27 --labels=role=legacy       # pretend this is "outside" the Service system
kubectl wait --for=condition=Ready pod/legacy --timeout=60s
LEGACY_IP=$(kubectl get pod legacy -o jsonpath='{.status.podIP}')

cat > manual.yaml <<EOF
apiVersion: v1
kind: Service
metadata:
  name: legacy
spec:
  ports:
    - name: http
      port: 80
      targetPort: 80
---
apiVersion: discovery.k8s.io/v1
kind: EndpointSlice
metadata:
  name: legacy-1
  labels:
    kubernetes.io/service-name: legacy
addressType: IPv4
ports:
  - name: http
    port: 80
    protocol: TCP
endpoints:
  - addresses: ["$LEGACY_IP"]
    conditions:
      ready: true
EOF

kubectl apply -f manual.yaml
kubectl describe svc legacy | grep -E "Selector|Endpoints"       # Selector: <none>, Endpoints: <your IP>:80
kubectl exec client -- curl -sI http://legacy | head -1
kubectl delete -f manual.yaml && kubectl delete pod legacy --now
```

### Lab 7.12.11 — Session affinity

```bash
kubectl patch svc web -p '{"spec":{"sessionAffinity":"ClientIP"}}'
kubectl exec client -- sh -c 'for i in $(seq 1 15); do curl -s http://web; done | sort | uniq -c'    # one Pod gets all 15

kubectl patch svc web -p '{"spec":{"sessionAffinity":"None"}}'
kubectl exec client -- sh -c 'for i in $(seq 1 15); do curl -s http://web; done | sort | uniq -c'    # spread again
```

### Lab 7.12.12 — Look at kube-proxy's rules

```bash
kubectl -n kube-system get cm kube-proxy -o jsonpath='{.data.config\.conf}' | grep -i "mode:"
kubectl -n kube-system get pods -l k8s-app=kube-proxy -o wide

CIP=$(kubectl get svc web -o jsonpath='{.spec.clusterIP}')
docker exec dev-worker iptables-save -t nat | grep -E "ch07/web:http cluster IP"
SVC_CHAIN=$(docker exec dev-worker iptables-save -t nat | grep "ch07/web:http cluster IP" | grep -o 'KUBE-SVC-[A-Z0-9]*' | head -1)
echo $SVC_CHAIN
docker exec dev-worker iptables-save -t nat | grep -E "^-A $SVC_CHAIN"          # random-probability rules → KUBE-SEP chains
docker exec dev-worker iptables-save -t nat | grep -E "^-A KUBE-SEP" | grep DNAT | head    # DNAT to Pod IPs
```

You should see one rule per endpoint, with probabilities like `0.33333333349` and `0.5`, ending in a plain jump, and `DNAT --to-destination <PodIP>:80` lines. (If your cluster uses **nftables** or **IPVS** mode, use `nft list ruleset` or `ipvsadm -Ln` in the node instead.) Scale the Deployment and re-run to see the rules change.

### Lab 7.12.13 — Service debugging challenge

Deploy three broken applications and find what's wrong with each **using only kubectl**:

**`broken.yaml`**

```yaml
# App A: Service selector doesn't match
apiVersion: apps/v1
kind: Deployment
metadata: { name: app-a }
spec:
  replicas: 2
  selector: { matchLabels: { app: app-a } }
  template:
    metadata: { labels: { app: app-a } }
    spec:
      containers: [{ name: nginx, image: nginx:1.27, ports: [{ containerPort: 80 }] }]
---
apiVersion: v1
kind: Service
metadata: { name: app-a }
spec:
  selector: { app: app-aa }
  ports: [{ port: 80, targetPort: 80 }]
---
# App B: wrong targetPort
apiVersion: apps/v1
kind: Deployment
metadata: { name: app-b }
spec:
  replicas: 2
  selector: { matchLabels: { app: app-b } }
  template:
    metadata: { labels: { app: app-b } }
    spec:
      containers: [{ name: nginx, image: nginx:1.27, ports: [{ containerPort: 80 }] }]
---
apiVersion: v1
kind: Service
metadata: { name: app-b }
spec:
  selector: { app: app-b }
  ports: [{ port: 80, targetPort: 8080 }]
---
# App C: readiness probe never passes
apiVersion: apps/v1
kind: Deployment
metadata: { name: app-c }
spec:
  replicas: 2
  selector: { matchLabels: { app: app-c } }
  template:
    metadata: { labels: { app: app-c } }
    spec:
      containers:
        - name: nginx
          image: nginx:1.27
          ports: [{ containerPort: 80 }]
          readinessProbe: { httpGet: { path: /healthz, port: 80 }, periodSeconds: 3 }
---
apiVersion: v1
kind: Service
metadata: { name: app-c }
spec:
  selector: { app: app-c }
  ports: [{ port: 80, targetPort: 80 }]
```

```bash
kubectl apply -f broken.yaml
sleep 20
for s in app-a app-b app-c; do
  echo "== $s"; kubectl exec client -- curl -s -m 3 -o /dev/null -w "%{http_code}\n" http://$s || echo "FAILED (exit $?)"
done
```

For each, write down: the symptom, the commands you used to find the cause, and the fix. (Solutions are in Section 7.14.)

### Lab 7.12.14 — Clean up

```bash
kubectl delete namespace ch07
kubectl config set-context --current --namespace=default
# stop cloud-provider-kind (Ctrl+C in its terminal) if you started it
```

---

## 7.13 Common Pitfalls and Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Service has no endpoints | Selector/labels mismatch, or Pods not Ready | `kubectl get pods --show-labels`, `describe svc`, readiness probes |
| `Connection refused` via Service, works via port-forward to Pod | Wrong `targetPort`, or Service port mismatch | Verify container port; use named ports |
| App listens on `127.0.0.1` only | Bound to loopback inside the Pod | Bind to `0.0.0.0` |
| Can't resolve `web` from another namespace | Short names are namespace-local | Use `web.<ns>` or the FQDN |
| DNS slow or failing for external names | `ndots:5` search-path expansion, CoreDNS overload | Trailing dot, `dnsConfig`, NodeLocal DNSCache, check CoreDNS logs |
| `ping <service>` fails | ClusterIP is virtual, no ICMP | Test with `curl`/`nc`, not ping |
| NodePort unreachable from host (macOS/Windows kind) | Node IPs are inside Docker's VM | `extraPortMappings`, `port-forward`, or `docker exec` |
| `LoadBalancer` stuck `<pending>` | No LB provider | Cloud: check cloud-controller-manager/quotas. Local: MetalLB / cloud-provider-kind / tunnel |
| Traffic skewed to few Pods | Long-lived connections, keep-alive, HTTP/2 or gRPC | L7 balancing, headless + client-side LB, connection recycling |
| Source IP wrong (shows a node IP) | SNAT with `externalTrafficPolicy: Cluster` | `externalTrafficPolicy: Local` or proxy protocol |
| Requests fail briefly during rollouts | Endpoint removal races with SIGTERM; no `preStop` | Readiness probes, `preStop` sleep, graceful shutdown (Chapters 5–6) |
| New Service invisible via env vars in old Pods | Env vars injected only at Pod start | Use DNS |
| Service port conflicts in multi-port Service | Missing port names | Name every port when more than one |
| Timeouts between Pods only in some namespaces | NetworkPolicy default-deny | Review policies (Chapter 18) |
| kube-proxy rules stale/missing on one node | kube-proxy Pod unhealthy on that node | `kubectl -n kube-system logs <kube-proxy-pod>`; restart it |
| `nodePort` out of range | Outside 30000–32767 | Pick a value in range (or change the API server flag) |

---

## 7.14 Exercises

### Exercise 1 — Concept check
1. Why is a Service's ClusterIP called *virtual*? What implements it?
2. What's the relationship between a Service, EndpointSlices, and Pod readiness?
3. Explain the difference between `port`, `targetPort`, and `nodePort`.
4. Why can't you `ping` a ClusterIP but can `curl` it?
5. What does `clusterIP: None` change?
6. What does `ndots:5` mean for the name `api.example.com`?
7. Why does load balancing through a Service not spread the load evenly for a single long-lived gRPC connection?
8. When would you use `externalTrafficPolicy: Local`, and what is the drawback?

### Exercise 2 — Design the Services
An application has: a `frontend` (port 3000, needs external HTTP access), an `api` (port 8080, internal only, exposes metrics on 9090), a `postgres` StatefulSet (port 5432, stable per-Pod DNS names), and an external SaaS at `mail.vendor.com`. Write the Service manifests (type, ports, names, selectors) for each and justify the type you choose.

### Exercise 3 — Prove readiness gating
Deploy a Deployment with 3 replicas and a readiness probe that checks for a file `/tmp/ready`. Create a Service. Show, with `EndpointSlice` output and a curl loop, that (a) with no files created the Service has no endpoints, (b) creating the file in only one Pod results in exactly that Pod answering, and (c) deleting the file removes it again without restarting the Pod.

### Exercise 4 — DNS exploration
From a client Pod, gather: the contents of `/etc/resolv.conf`; the answer for `kubernetes.default`; the Service CIDR (derive it from the `kubernetes` Service and the CoreDNS Service IPs); and the difference in answers for a normal vs headless Service. Explain each search domain listed.

### Exercise 5 — Multi-port and named ports
Create a Deployment whose Pod exposes named ports `http` (80) and `alt` (8081; use a second container such as `hashicorp/http-echo` with `-listen=:8081`). Write a Service exposing both ports with names, and demonstrate reaching each. Then change the container's `alt` port number in the Deployment to 8082 (also update the `-listen` arg) **without changing the Service**, and show that it still works.

### Exercise 6 — Client-side load balancing with headless
Write a small shell loop that resolves a headless Service name (`nslookup`), picks each returned IP in turn, and curls it directly, printing which Pod answered. Compare with curling the ClusterIP Service of the same Pods. When is this approach preferable?

### Exercise 7 — Service without selector
Simulate "an external database" with a standalone Pod in another namespace. Create a Service `extdb` **without** a selector plus an EndpointSlice that targets the external Pod's IP. Show a client reaching it through `extdb`. Then simulate a migration: create a second Pod and add it to the EndpointSlice (or create a second slice) and show load balancing across both.

### Exercise 8 — kube-proxy rule archaeology
For a Service with 4 endpoints, find in the iptables NAT table: the rule that matches the ClusterIP; the `KUBE-SVC-*` chain; the probability values for each endpoint rule; the `DNAT` targets. Explain why the probabilities are `1/4, 1/3, 1/2, 1` (i.e. `0.25`, `0.333…`, `0.5`, and a final unconditional jump).

### Exercise 9 — NodePort vs port-forward vs Ingress (analysis)
Create a comparison table for exposing a web app to (a) a developer's laptop, (b) a QA team on the company network, (c) the public internet. For each, choose a method and describe security implications and operational costs.

### Exercise 10 — Challenge: A "service doctor" script
Write `svc-doctor <service> [namespace]` that prints: Service type/ClusterIP/ports/selector; the pods matching the selector with their readiness; the EndpointSlice addresses with readiness; whether each `targetPort` (or named port) exists on the matching Pods' containers; a DNS lookup from a temporary Pod; and a final HTTP/TCP connectivity result. It should print actionable hints ("selector matches 0 Pods", "no Ready Pods", "port name `http` not found on Pod `x`").

---

## 7.15 Exercise Solutions

<details>
<summary><strong>Solution 1 — Concept check</strong></summary>

1. No network interface owns the ClusterIP; it exists only in packet-forwarding rules that **kube-proxy** (or an eBPF CNI) programs on every node, which rewrite the destination to a chosen Pod IP (DNAT).
2. The Service's selector picks Pods; the EndpointSlice controller lists the IPs of matching Pods and records whether each is **Ready**; kube-proxy only load-balances to Ready endpoints, so readiness controls traffic.
3. `port` is what clients use on the Service IP; `targetPort` is the container port (number or name) on the Pods; `nodePort` is the port opened on every node for NodePort/LoadBalancer Services.
4. There are DNAT rules only for the Service's TCP/UDP/SCTP ports; nothing replies to ICMP for a virtual IP.
5. It creates a **headless** Service: no virtual IP or kube-proxy load balancing; DNS returns the Pod IPs directly.
6. `api.example.com` has 2 dots (< 5), so the resolver first tries it with each search domain appended (e.g., `api.example.com.<ns>.svc.cluster.local`, …) before the name as-is: extra failing lookups. A trailing dot (`api.example.com.`) skips the search list.
7. Balancing happens per connection. A single long-lived HTTP/2 connection multiplexes all requests over one TCP connection, which is pinned to one Pod for its life.
8. To preserve the client's source IP and avoid an extra hop. Drawback: only nodes with local endpoints pass health checks; traffic may be unevenly spread across Pods, and you must schedule Pods to cover the nodes that receive traffic.
</details>

<details>
<summary><strong>Solution 2 — Design the Services</strong></summary>

```yaml
# frontend: external HTTP → LoadBalancer (or ClusterIP behind an Ingress, Chapter 8)
apiVersion: v1
kind: Service
metadata: { name: frontend }
spec:
  type: LoadBalancer
  selector: { app: frontend }
  ports: [{ name: http, port: 80, targetPort: 3000 }]
---
# api: internal only → ClusterIP, with a metrics port
apiVersion: v1
kind: Service
metadata: { name: api }
spec:
  selector: { app: api }
  ports:
    - { name: http,    port: 80,   targetPort: 8080 }
    - { name: metrics, port: 9090, targetPort: 9090 }
---
# postgres: headless for StatefulSet stable names (postgres-0.postgres...)
apiVersion: v1
kind: Service
metadata: { name: postgres }
spec:
  clusterIP: None
  selector: { app: postgres }
  ports: [{ name: pg, port: 5432 }]
---
# external SaaS: ExternalName alias
apiVersion: v1
kind: Service
metadata: { name: mail }
spec:
  type: ExternalName
  externalName: mail.vendor.com
```
Caveat for `mail`: HTTPS/SNI/Host header use the name `mail`, not `mail.vendor.com`, so clients should generally call `mail.vendor.com` directly for TLS or configure the app with the real hostname. ExternalName is best for plain DNS aliasing.
</details>

<details>
<summary><strong>Solution 3 — Prove readiness gating</strong></summary>

```yaml
# Deployment: nginx with readinessProbe: exec: {command: ["cat","/tmp/ready"]}, periodSeconds: 2; POD_NAME index page as in Lab 7.12.1
```
```bash
kubectl get endpointslice -l kubernetes.io/service-name=gate       # no endpoints (ENDPOINTS <unset>)
kubectl exec client -- curl -s -m 2 http://gate; echo "exit=$?"    # fails
POD=$(kubectl get pod -l app=gate -o name | head -1)
kubectl exec $POD -- touch /tmp/ready; sleep 4
kubectl exec client -- sh -c 'for i in $(seq 1 10); do curl -s http://gate; done | sort | uniq -c'   # only that Pod
kubectl exec $POD -- rm /tmp/ready; sleep 4
kubectl get endpointslice -l kubernetes.io/service-name=gate       # empty again
kubectl get pod -l app=gate                                        # RESTARTS still 0
```
</details>

<details>
<summary><strong>Solution 4 — DNS exploration</strong></summary>

```bash
kubectl exec client -- cat /etc/resolv.conf
kubectl exec client -- nslookup kubernetes.default
kubectl get svc kubernetes -o jsonpath='{.spec.clusterIP}'          # e.g. 10.96.0.1 → Service CIDR 10.96.0.0/16 (kubeadm default /16 in kind)
kubectl -n kube-system get svc kube-dns -o jsonpath='{.spec.clusterIP}'   # 10.96.0.10
kubectl exec client -- nslookup web
kubectl exec client -- nslookup web-headless
```
Search domains: `<ns>.svc.cluster.local` (same-namespace Services by short name), `svc.cluster.local` (`name.otherns`), `cluster.local` (`name.otherns.svc`). Headless returns multiple Pod IPs; a normal Service returns its single ClusterIP.
</details>

<details>
<summary><strong>Solution 5 — Multi-port and named ports</strong></summary>

```yaml
containers:
  - name: nginx
    image: nginx:1.27
    ports: [{ name: http, containerPort: 80 }]
  - name: alt
    image: hashicorp/http-echo:1.0
    args: ["-listen=:8081", "-text=alt"]
    ports: [{ name: alt, containerPort: 8081 }]
---
apiVersion: v1
kind: Service
metadata: { name: multi }
spec:
  selector: { app: multi }
  ports:
    - { name: http, port: 80,   targetPort: http }
    - { name: alt,  port: 8081, targetPort: alt }
```
Test: `curl http://multi` and `curl http://multi:8081`. Change to 8082 by editing the container port **and** `-listen=:8082`; after the rollout, both requests still work because the Service refers to the port **name** (`alt`), resolved per Pod.
</details>

<details>
<summary><strong>Solution 6 — Client-side load balancing with headless</strong></summary>

```bash
kubectl exec client -- sh -c '
for ip in $(nslookup web-headless | awk "/^Address/ && !/#/ {print \$2}" | sort -u); do
  echo -n "$ip -> "; curl -s http://$ip
done'
```
(Parsing `nslookup` output varies by implementation; alternatives: `getent hosts web-headless`, `dig +short web-headless` in netshoot.) The ClusterIP approach balances per connection automatically, while the headless approach gives clients (or libraries such as gRPC's `dns:///` resolver) the full list so they can balance **per request**, which is preferable for long-lived multiplexed connections and for peer discovery.
</details>

<details>
<summary><strong>Solution 7 — Service without selector</strong></summary>

Same pattern as Lab 7.12.10, with the "external" Pod in another namespace (its Pod IP is reachable cluster-wide). For the migration step, add a second address to the same slice:

```yaml
endpoints:
  - addresses: ["10.244.1.20"]
    conditions: { ready: true }
  - addresses: ["10.244.2.31"]
    conditions: { ready: true }
```
Or create `legacy-2` with the same `kubernetes.io/service-name` label. A curl loop shows both backends answering (use a different index page in each to see it).
</details>

<details>
<summary><strong>Solution 8 — kube-proxy rule archaeology</strong></summary>

```bash
docker exec dev-worker iptables-save -t nat | grep 'ch07/web:http cluster IP'
# -A KUBE-SERVICES -d <ClusterIP>/32 -p tcp -m comment --comment "ch07/web:http cluster IP" -m tcp --dport 80 -j KUBE-SVC-XXXX
docker exec dev-worker iptables-save -t nat | grep '^-A KUBE-SVC-XXXX'
# -m statistic --mode random --probability 0.25000000000 -j KUBE-SEP-AAA
# -m statistic --mode random --probability 0.33333333349 -j KUBE-SEP-BBB
# -m statistic --mode random --probability 0.50000000000 -j KUBE-SEP-CCC
# -j KUBE-SEP-DDD
docker exec dev-worker iptables-save -t nat | grep -A3 '^-A KUBE-SEP-AAA'    # ... -j DNAT --to-destination 10.244.x.y:80
```
Rules are evaluated in order: the first matches 1/4 of connections; of the remaining 3/4, the second must take 1/3 (giving 1/4 overall); of the remaining 1/2, the third takes 1/2 (1/4 overall); the last gets everything left (1/4). This yields a uniform 25% each.
</details>

<details>
<summary><strong>Solution 9 — NodePort vs port-forward vs Ingress</strong></summary>

| Audience | Method | Security / operations |
|---|---|---|
| Developer laptop | `kubectl port-forward` | Uses the developer's API credentials (RBAC-controlled), nothing exposed; per-session, not for sharing |
| QA team (company network) | Internal LoadBalancer or Ingress with an internal IP/host (or NodePort in small on-prem) | Restrict by network/firewall/SSO; NodePort exposes every node and needs stable node IPs |
| Public internet | Ingress/Gateway (one LB, TLS, WAF/rate limits) | Terminate TLS, authenticate, rate-limit; monitor; avoid exposing NodePorts publicly; costs of LBs and certificate management |
</details>

<details>
<summary><strong>Solution 10 — service doctor (sample)</strong></summary>

```bash
svc-doctor() {
  local s="${1:?service}" ns="${2:-$(kubectl config view --minify -o jsonpath='{..namespace}')}"; ns="${ns:-default}"
  echo "== Service $ns/$s"
  kubectl -n "$ns" get svc "$s" -o jsonpath='type={.spec.type} clusterIP={.spec.clusterIP}{"\n"}selector={.spec.selector}{"\n"}ports={.spec.ports}{"\n"}'
  local sel; sel=$(kubectl -n "$ns" get svc "$s" -o go-template='{{range $k,$v := .spec.selector}}{{$k}}={{$v}},{{end}}' | sed 's/,$//')
  if [ -z "$sel" ]; then echo "HINT: no selector; endpoints must be managed manually (EndpointSlice)"; else
    echo "== Pods for selector [$sel]"
    kubectl -n "$ns" get pods -l "$sel" -o wide
    n=$(kubectl -n "$ns" get pods -l "$sel" --no-headers 2>/dev/null | wc -l)
    [ "$n" -eq 0 ] && echo "HINT: selector matches 0 Pods (check labels/namespace)"
    r=$(kubectl -n "$ns" get pods -l "$sel" --no-headers 2>/dev/null | awk '{split($2,a,"/"); if (a[1]==a[2] && $3=="Running") print}' | wc -l)
    [ "$n" -gt 0 ] && [ "$r" -eq 0 ] && echo "HINT: Pods exist but none are Ready (readiness probe?)"
  fi
  echo "== EndpointSlices"
  kubectl -n "$ns" get endpointslice -l kubernetes.io/service-name="$s" \
    -o jsonpath='{range .items[*].endpoints[*]}{.addresses[0]}{" ready="}{.conditions.ready}{"\n"}{end}'
  echo "== targetPort check"
  for tp in $(kubectl -n "$ns" get svc "$s" -o jsonpath='{.spec.ports[*].targetPort}'); do
    if [[ "$tp" =~ ^[0-9]+$ ]]; then
      echo "targetPort $tp (number): verify the app listens on it (kubectl port-forward to a Pod)"
    else
      found=$(kubectl -n "$ns" get pods -l "$sel" -o jsonpath="{.items[0].spec.containers[*].ports[?(@.name=='$tp')].containerPort}")
      [ -z "$found" ] && echo "HINT: port name '$tp' not found on Pods" || echo "port name '$tp' -> $found"
    fi
  done
  echo "== DNS + connectivity from a temporary Pod"
  kubectl -n "$ns" run "svcdoc-$RANDOM" --rm -i --restart=Never --image=curlimages/curl -- \
    sh -c "nslookup $s; curl -s -m 3 -o /dev/null -w 'HTTP %{http_code}\n' http://$s || echo 'connect failed'"
}
```
</details>

<details>
<summary><strong>Solution to Lab 7.12.13 — the three broken apps</strong></summary>

- **app-a** (selector mismatch): `kubectl describe svc app-a` → `Endpoints: <none>`; `kubectl get pods --show-labels` shows `app=app-a`, but the Service selects `app-aa`. Fix: `kubectl patch svc app-a -p '{"spec":{"selector":{"app":"app-a"}}}'`.
- **app-b** (wrong targetPort): endpoints exist (`kubectl get endpointslice -l kubernetes.io/service-name=app-b` shows port 8080), but `curl` gets *connection refused*. `kubectl exec client -- curl http://<podIP>:80` works, proving the Pod is fine. Fix: `kubectl patch svc app-b --type=json -p '[{"op":"replace","path":"/spec/ports/0/targetPort","value":80}]'`.
- **app-c** (readiness never passes): Pods `Running 0/2`; `kubectl describe pod -l app=app-c` shows `Readiness probe failed: HTTP probe failed with statuscode: 404`; the EndpointSlice has no ready endpoints. Fix: change the probe path to `/` (`kubectl patch deployment app-c --type=json -p '[{"op":"replace","path":"/spec/template/spec/containers/0/readinessProbe/httpGet/path","value":"/"}]'`).
</details>

---

## 7.16 Quick Reference Cheat Sheet

```yaml
# ---------- Service skeletons ----------
apiVersion: v1
kind: Service
metadata: { name: web }
spec:
  type: ClusterIP | NodePort | LoadBalancer | ExternalName
  selector: { app: web }
  ports:
    - { name: http, protocol: TCP, port: 80, targetPort: http, nodePort: 30080 }   # nodePort only for NodePort/LB
  sessionAffinity: None | ClientIP
  externalTrafficPolicy: Cluster | Local          # NodePort/LB
  # headless:      clusterIP: None
  # externalName:  type: ExternalName, externalName: db.example.com
  # no selector:   omit selector, create an EndpointSlice labeled kubernetes.io/service-name: NAME
```

```bash
# ---------- Commands ----------
kubectl expose deployment NAME --port=80 --target-port=8080 [--type=NodePort|LoadBalancer] [--name=svc]
kubectl create service clusterip|nodeport|loadbalancer|externalname NAME --tcp=80:8080
kubectl get svc [-o wide] ; kubectl describe svc NAME
kubectl get endpointslice -l kubernetes.io/service-name=NAME
kubectl get pods -l KEY=VAL --show-labels
kubectl port-forward svc/NAME 8080:80
kubectl run c --rm -it --restart=Never --image=curlimages/curl -- curl -s http://NAME[.NS]
kubectl run n --rm -it --restart=Never --image=nicolaka/netshoot -- bash
kubectl exec POD -- nslookup NAME ; kubectl exec POD -- cat /etc/resolv.conf
kubectl -n kube-system get pods -l k8s-app=kube-proxy ; kubectl -n kube-system logs -l k8s-app=kube-dns
```

**DNS names:** `svc` · `svc.ns` · `svc.ns.svc` · `svc.ns.svc.cluster.local` · SRV: `_port._proto.svc.ns.svc.cluster.local` · StatefulSet Pod: `pod-0.svc.ns.svc.cluster.local`

**Ports and ranges:** NodePort `30000–32767` · CoreDNS Service usually `<service-CIDR>.10` · `ndots:5` · sessionAffinity timeout default `10800s`

---

## 7.17 Chapter Summary

- **Services** give a dynamic set of Pods a stable virtual IP, DNS name, and L4 load balancing. They're API objects implemented by **kube-proxy** rules (or an eBPF CNI), not by a running proxy.
- A Service's **selector** picks Pods; **EndpointSlices** list the **Ready** ones, so readiness probes control traffic.
- Types: **ClusterIP** (internal), **NodePort** (port on every node), **LoadBalancer** (cloud LB, builds on NodePort), **ExternalName** (DNS alias), **headless** (`clusterIP: None`, DNS returns Pod IPs). Services **without selectors** front external backends via manual EndpointSlices.
- **DNS** is the discovery mechanism: `svc`, `svc.ns`, FQDN, SRV records; `ndots:5` affects external lookups. Environment-variable discovery is order-dependent.
- Load balancing is **per connection**; long-lived connections need L7 balancing or client-side balancing. Session affinity and traffic policies tune behavior and source-IP preservation.
- Debug **outward from the Pods**: Pods Ready? → selector/endpoints → Pod direct → targetPort → DNS → ClusterIP → policies/CNI.
- On kind, reach NodePorts through `extraPortMappings`, `docker exec`, or port-forward; use MetalLB or cloud-provider-kind for LoadBalancers.

---

## 7.18 Self-Assessment Quiz

**1.** Which component programs the rules that make a ClusterIP work?
A) CoreDNS  B) kube-proxy (or an eBPF CNI)  C) kubelet  D) The scheduler

**2.** A Service's `Endpoints` shows `<none>`. What are the two most likely causes?

**3.** Which value must be in the range 30000–32767 by default?
A) `port`  B) `targetPort`  C) `nodePort`  D) `containerPort`

**4.** What does a headless Service return for a DNS lookup?
A) Its ClusterIP  B) The IPs of the Ready Pods  C) A CNAME  D) Nothing

**5.** From namespace `a`, how do you reach Service `db` in namespace `b`?

**6.** True or false: `ping <ClusterIP>` should work when the Service is healthy.

**7.** Why might a gRPC client keep talking to one Pod after you scale the Deployment from 3 to 10?

**8.** What's the effect of `externalTrafficPolicy: Local` on client source IP?

**9.** What creates the EndpointSlices for a Service that has **no** selector?

**10.** A Pod started before Service `cache` existed. Will `CACHE_SERVICE_HOST` be in its environment?

**11.** Which Service type creates an external cloud load balancer?

**12.** `curl` to a Service gives "connection refused", but `curl` to a Pod IP on the container port works. What is wrong?

<details>
<summary><strong>Answers</strong></summary>

1. **B**.
2. The selector doesn't match the Pods' labels (or the Pods are in another namespace), or the matching Pods aren't Ready.
3. **C**.
4. **B**.
5. `db.b` (or `db.b.svc.cluster.local`).
6. **False**: ClusterIPs only forward the Service's TCP/UDP/SCTP ports; ICMP isn't answered.
7. Load balancing is per connection; the existing HTTP/2 connection stays with its original Pod. Use L7/client-side balancing or recycle connections.
8. It **preserves** the original client source IP (no SNAT to a node IP), at the cost of only routing to local endpoints.
9. You do (or an external controller): create EndpointSlices labeled `kubernetes.io/service-name: <svc>`.
10. **No**: env vars are injected only for Services that exist when the Pod starts.
11. **LoadBalancer**.
12. The Service's `targetPort` (or named port) doesn't match the port the container actually listens on.
</details>

---

## 7.19 Further Reading

- Service: <https://kubernetes.io/docs/concepts/services-networking/service/>
- EndpointSlices: <https://kubernetes.io/docs/concepts/services-networking/endpoint-slices/>
- DNS for Services and Pods: <https://kubernetes.io/docs/concepts/services-networking/dns-pod-service/>
- Connecting Applications with Services: <https://kubernetes.io/docs/tutorials/services/connect-applications-service/>
- Virtual IPs and Service Proxies: <https://kubernetes.io/docs/reference/networking/virtual-ips/>
- Debug Services: <https://kubernetes.io/docs/tasks/debug/debug-application/debug-service/>
- The Kubernetes network model: <https://kubernetes.io/docs/concepts/services-networking/>
- kind: LoadBalancer guide: <https://kind.sigs.k8s.io/docs/user/loadbalancer/>
- MetalLB: <https://metallb.io/>

---

## Cleanup Checklist (before Chapter 8)

- [ ] Namespace `ch07` deleted; context namespace back to `default`
- [ ] `cloud-provider-kind` (if used) stopped
- [ ] `kubectl get svc -A` shows only system Services
- [ ] You can trace a request from a client Pod through DNS, the ClusterIP, kube-proxy rules, and a Pod
- [ ] Manifests saved in `~/k8s-course/ch07/`

**Next up → Chapter 8: Ingress and Gateway API**
