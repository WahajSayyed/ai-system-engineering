# Chapter 8: Ingress and Gateway API

> **Part 2 — Core Workloads** | Estimated time: 8–10 hours | Level: Intermediate

## What you will learn

By the end of this chapter you will be able to:

- Explain why Services alone aren't enough for HTTP(S) traffic and what **L7 routing** adds
- Distinguish an **Ingress resource** from an **Ingress controller**, and the **data plane** from the **control plane**
- Write Ingress manifests for host-based and path-based routing, default backends, and TLS, and predict how `pathType` matches
- Understand why **Ingress is frozen** and **Gateway API** is the successor, and explain its role-oriented model (`GatewayClass`, `Gateway`, `HTTPRoute`, `ReferenceGrant`)
- Use Gateway API for header/path matching, weighted traffic splitting (canary), redirects, rewrites, and cross-namespace routing
- Terminate TLS at the edge and automate certificates with **cert-manager** (self-signed locally; Let's Encrypt in real clusters)
- Choose a controller sensibly, and **know that `ingress-nginx` was retired in March 2026**
- Debug routing problems systematically (404s, 502/503s, TLS errors)

## Prerequisites

- Chapters 1–7 completed (especially Services, DNS, and `port-forward`)
- The `kind-dev` cluster running
- **Helm** installed (used here only as an installer; Chapter 22 teaches it properly):
  `brew install helm` (macOS), `winget install Helm.Helm` (Windows), or the official install script for Linux (<https://helm.sh/docs/intro/install/>)

> **Heads-up on versions:** Gateway API, Envoy Gateway, Traefik, and cert-manager release frequently. The install commands below pin versions that were current when this chapter was written. Before running them, check each project's install page (links in *Further Reading*) and use a current version.

---

## 8.1 Why Services Aren't Enough for the Web

From Chapter 7, to expose an app you can use `NodePort` or `LoadBalancer`. For a real web platform that has limits:

| Problem | Why Services struggle |
|---|---|
| **Cost and sprawl** | One cloud load balancer *per Service* (often $15–25+/month each, plus a public IP) |
| **No HTTP awareness** | Services are **L4** (TCP/UDP): no host names, URL paths, headers, redirects |
| **TLS everywhere** | You'd have to implement certificates and HTTPS in every app |
| **Awkward ports** | NodePorts in the 30000+ range |
| **Common features missing** | Rate limits, auth, retries, timeouts, compression, canary weights |

The solution is **one (or a few) shared entry points** that understand HTTP and route requests to many Services:

```
                                    ┌─► Service "web"     (host: www.example.com, path /)
 Internet ─► 1 Load Balancer ─► Proxy ─► Service "api"     (host: www.example.com, path /api)
              (one public IP)   (L7)  └─► Service "admin"   (host: admin.example.com)
```

Kubernetes has **two APIs** for configuring that entry point:

| API | Status | Summary |
|---|---|---|
| **Ingress** (`networking.k8s.io/v1`) | Stable but **frozen**: no new features | Simple HTTP(S) routing (hosts, paths, TLS); everything else via non-portable annotations |
| **Gateway API** (`gateway.networking.k8s.io`) | Actively developed; core resources GA | Richer, role-oriented, portable successor: headers, weights, redirects, rewrites, gRPC, TLS routes, cross-namespace delegation |

---

## 8.2 ⚠️ Status Check: `ingress-nginx` Is Retired

For years the default answer to "which Ingress controller?" was **ingress-nginx** (the Kubernetes community project). **That project was retired in March 2026**: no more releases, bug fixes, or security patches upstream. Existing installations keep running, but they are accumulating unpatched risk.

What this means for you:

- **Do not deploy ingress-nginx in new clusters.** Many older tutorials still tell you to; ignore them.
- Check existing clusters: `kubectl get pods -A --selector app.kubernetes.io/name=ingress-nginx`
- Plan a migration to **Gateway API** or to another actively maintained controller (Traefik, HAProxy, Envoy-based controllers, F5's NGINX Ingress Controller, cloud-provider controllers, Cilium, Istio, …)
- The NGINX *project* lives on in other forms (for example, **NGINX Gateway Fabric** implements Gateway API; **F5 NGINX Ingress Controller** is a different codebase). Don't confuse them with the retired community controller.
- Heavy reliance on `nginx.ingress.kubernetes.io/*` annotations (snippets, rewrites, auth) is the hardest part of migrating, which is exactly the portability problem Gateway API was designed to solve.

This chapter's labs use **Traefik** (for Ingress) and **Envoy Gateway** (for Gateway API).

---

## 8.3 Architecture: Resource vs Controller

An **Ingress** (or Gateway/HTTPRoute) object is just **configuration**: rules stored in etcd. **Nothing happens unless a controller is installed that implements it.** A fresh cluster has no Ingress controller.

```
┌──────────────────────── CONTROL PLANE (configuration) ────────────────────────┐
│  You ──kubectl apply──► Ingress / Gateway / HTTPRoute objects                  │
│                                  │ (watch)                                     │
│                          Controller Pod(s) ── translates rules into ─┐         │
└──────────────────────────────────────────────────────────────────────┼─────────┘
                                                                       ▼
┌──────────────────────────── DATA PLANE (traffic) ──────────────────────────────┐
│  Client ─► Load Balancer ─► Proxy Pods (Traefik / Envoy / HAProxy / NGINX ...) │
│                                 │ matches host/path/headers                     │
│                                 ▼                                               │
│                       Pod IPs behind the Service (usually direct, via           │
│                       EndpointSlices; kube-proxy is bypassed)                   │
└─────────────────────────────────────────────────────────────────────────────────┘
```

Key points:

- The **proxy** (data plane) receives real traffic; the **controller** configures it from Kubernetes objects. In some products both live in one Pod; in others (Envoy Gateway) they're separate.
- The proxy itself is exposed to the outside world by a **Service of type LoadBalancer** (cloud) or NodePort/hostPort (bare metal), which is the "one load balancer" in the diagram.
- Ingress/Gateway **routes to Services**, but most controllers send traffic **straight to the Pod IPs** listed in the Service's EndpointSlices (enabling smarter L7 balancing and retries).
- Because the controller is software you run, you must **operate it**: replicas, upgrades, resource limits, security patches.

---

## 8.4 The Ingress Resource

### 8.4.1 IngressClass

An **IngressClass** names a controller implementation. An Ingress picks one with `spec.ingressClassName`. A cluster can run several controllers (e.g. one public, one internal).

```yaml
apiVersion: networking.k8s.io/v1
kind: IngressClass
metadata:
  name: traefik
  # annotations: { ingressclass.kubernetes.io/is-default-class: "true" }   # optional default
spec:
  controller: traefik.io/ingress-controller
```

```bash
kubectl get ingressclass
```

If an Ingress has no `ingressClassName` and no default class exists, **no controller will pick it up**, a classic "my Ingress does nothing" cause.

### 8.4.2 A basic Ingress

```yaml
apiVersion: networking.k8s.io/v1
kind: Ingress
metadata:
  name: apps
spec:
  ingressClassName: traefik
  rules:
    - host: apps.example.com            # optional: omit to match any host
      http:
        paths:
          - path: /app1
            pathType: Prefix
            backend:
              service:
                name: app1
                port:
                  number: 80            # or: name: http
          - path: /app2
            pathType: Prefix
            backend:
              service:
                name: app2
                port:
                  number: 80
```

### 8.4.3 `pathType`: how paths are matched

| `pathType` | Behavior |
|---|---|
| **Exact** | Matches the URL path exactly (case-sensitive). `/foo` ≠ `/foo/` |
| **Prefix** | Matches on **path elements** split by `/`. `/foo` matches `/foo`, `/foo/`, `/foo/bar` but **not** `/foobar` |
| **ImplementationSpecific** | Up to the controller (often regex-like); avoid for portability |

When several paths match, the **longest** match wins; **Exact** beats Prefix.

| Request | Rules | Winner |
|---|---|---|
| `/app1/x` | Prefix `/app1`, Prefix `/` | `/app1` (longest) |
| `/app1` | Exact `/app1`, Prefix `/app1` | Exact |
| `/app10` | Prefix `/app1` | **No match** (`app10` ≠ element `app1`) |

### 8.4.4 Common patterns

**Fan-out (path-based):** one host, different paths → different Services (see 8.4.2).

**Name-based virtual hosting:** different hosts → different Services.

```yaml
rules:
  - host: app1.example.com
    http:
      paths:
        - { path: /, pathType: Prefix, backend: { service: { name: app1, port: { number: 80 } } } }
  - host: app2.example.com
    http:
      paths:
        - { path: /, pathType: Prefix, backend: { service: { name: app2, port: { number: 80 } } } }
```

**Default backend:** where unmatched traffic goes.

```yaml
spec:
  defaultBackend:
    service: { name: not-found-page, port: { number: 80 } }
```

**Wildcard hosts:** `host: "*.example.com"` matches one DNS label (`a.example.com`, not `a.b.example.com` and not `example.com`).

### 8.4.5 TLS in an Ingress

```yaml
spec:
  tls:
    - hosts: ["secure.example.com"]
      secretName: secure-tls          # a Secret of type kubernetes.io/tls in the SAME namespace
  rules:
    - host: secure.example.com
      http:
        paths:
          - { path: /, pathType: Prefix, backend: { service: { name: app1, port: { number: 80 } } } }
```

The Secret holds the certificate chain and private key:

```bash
kubectl create secret tls secure-tls --cert=tls.crt --key=tls.key
```

The controller serves that certificate to clients that request `secure.example.com` using **SNI** (Server Name Indication), then proxies plain HTTP to the Pod (**TLS termination**).

### 8.4.6 What Ingress *can't* express (and the annotation problem)

The Ingress spec covers hosts, paths, and TLS. Everything else (HTTP→HTTPS redirects, URL rewrites, timeouts, body size limits, rate limits, CORS, auth, header manipulation, canary weights) is done with **controller-specific annotations or CRDs**:

```yaml
# Different controllers, same intent, incompatible syntax:
nginx.ingress.kubernetes.io/rewrite-target: /
traefik.ingress.kubernetes.io/router.middlewares: default-strip@kubernetescrd
haproxy.org/path-rewrite: ...
```

Consequences: manifests are **not portable**, behavior is **hard to review**, and annotations were a recurring source of **security issues** (arbitrary configuration snippets). This is the main reason Gateway API exists.

---

## 8.5 Choosing a Controller

| Category | Examples | Notes |
|---|---|---|
| **Traefik** | Traefik Proxy | Easy, dynamic, supports Ingress, its own CRDs, and Gateway API |
| **Envoy-based** | Envoy Gateway, Contour, Emissary, Istio gateways, Cilium | Strong L7 features; Gateway API–first |
| **NGINX-based** | NGINX Gateway Fabric (Gateway API), F5 NGINX Ingress Controller | Not the retired community controller |
| **HAProxy** | HAProxy Kubernetes Ingress Controller | High performance |
| **Cloud-native** | AWS Load Balancer Controller (ALB/NLB), GKE Gateway/Ingress, Azure Application Gateway for Containers | Integrates with the provider's managed LBs, WAF, certificates |
| **Service mesh gateways** | Istio, Linkerd + Gateway API | When you also need a mesh (Chapter 21) |

**Selection criteria:** Gateway API conformance and maturity; features you need (gRPC, WebSockets, rate limiting, WAF, auth, mTLS); operational model and observability; cloud integration; community/vendor support; migration path from what you run today.

> Check the Gateway API **implementations** page (<https://gateway-api.sigs.k8s.io/implementations/>) for conformance status.

---

## 8.6 TLS Essentials and cert-manager

### 8.6.1 TLS modes at the edge

| Mode | What happens | Use |
|---|---|---|
| **Termination** (most common) | Proxy decrypts HTTPS, forwards HTTP to Pods | Simple; traffic inside the cluster is plaintext unless you add mTLS/mesh |
| **Re-encrypt** | Proxy decrypts, then opens a *new* TLS connection to the Pod | Compliance; end-to-end encryption |
| **Passthrough** | Proxy forwards the encrypted stream untouched (routes by SNI) | The app terminates TLS itself; no L7 features |

### 8.6.2 Certificates by hand don't scale

Buying/renewing certificates manually and updating Secrets is error-prone. **cert-manager** automates the lifecycle inside Kubernetes.

**Core cert-manager objects**

| Object | Purpose |
|---|---|
| **Issuer / ClusterIssuer** | *Where* certificates come from: ACME (Let's Encrypt), a private CA, Vault, self-signed, cloud CAs |
| **Certificate** | Desired certificate (names, duration, key type, `secretName`) |
| **CertificateRequest / Order / Challenge** | Internal objects tracking issuance (useful for debugging) |
| **Secret** | The resulting `kubernetes.io/tls` Secret, kept renewed |

**Two ways to ask for certificates**

1. **Ingress-shim annotation:** annotate an Ingress with `cert-manager.io/cluster-issuer: <name>` and a `tls:` block; cert-manager creates the `Certificate` for you
2. **Explicit `Certificate` resource** (also what Gateway API users typically use, or its Gateway integration)

### 8.6.3 Let's Encrypt in a nutshell

- **ACME** protocol proves you control a domain:
  - **HTTP-01:** serve a token at `http://<domain>/.well-known/acme-challenge/...`; needs the domain publicly reachable on port 80; no wildcards
  - **DNS-01:** create a TXT record at `_acme-challenge.<domain>`; works for wildcards and private clusters; needs DNS provider credentials/integration
- **Staging vs production:** always test with the **staging** endpoint first (untrusted certs, generous limits). Production has strict **rate limits**
  - Staging: `https://acme-staging-v02.api.letsencrypt.org/directory`
  - Production: `https://acme-v02.api.letsencrypt.org/directory`
- Certificates are short-lived (currently ~90 days; the ecosystem is moving toward shorter) and cert-manager **renews automatically** (by default around two-thirds of the way through the lifetime)

A production ClusterIssuer (reference only: needs a real, publicly reachable domain):

```yaml
apiVersion: cert-manager.io/v1
kind: ClusterIssuer
metadata:
  name: letsencrypt-staging
spec:
  acme:
    server: https://acme-staging-v02.api.letsencrypt.org/directory
    email: you@example.com
    privateKeySecretRef:
      name: letsencrypt-staging-account-key
    solvers:
      - http01:
          ingress:
            ingressClassName: traefik
```

Locally you can't pass an ACME challenge for a made-up domain, so the lab uses a **self-signed ClusterIssuer**: the same machinery, no public DNS needed.

### 8.6.4 Other TLS best practices

- Redirect HTTP → HTTPS (and consider **HSTS**)
- Use modern TLS versions/ciphers (controller defaults are usually sensible; tighten if compliance requires)
- Keep private keys in Secrets with tight RBAC (Chapter 17); consider external secret stores (Chapter 9)
- Monitor **certificate expiry** (cert-manager exports metrics; alert well before expiry)
- Consider a **wildcard** certificate or one cert per hostname depending on blast radius and rate limits

---

## 8.7 Gateway API

### 8.7.1 Why a new API?

Ingress mixed infrastructure concerns (load balancers, listeners) and app concerns (routes) in one object and left everything advanced to annotations. Gateway API fixes that:

| Goal | How |
|---|---|
| **Role-oriented** | Different objects for infrastructure providers, cluster operators, and app developers; RBAC maps cleanly |
| **Expressive** | Header/query/method matching, weighted backends, redirects, rewrites, mirroring, timeouts: **in the spec**, not annotations |
| **Portable** | The same manifests work across conformant implementations |
| **Extensible** | Typed extension points (policies, filters) instead of annotation strings |
| **Multi-protocol** | HTTP, gRPC, TLS, TCP/UDP (varying maturity) |
| **Safe multi-tenancy** | Explicit cross-namespace permissions (`allowedRoutes`, `ReferenceGrant`) |

### 8.7.2 The resource model

```
 Infrastructure provider        Cluster operator                 Application developer
 ───────────────────────        ────────────────                 ─────────────────────
   GatewayClass  ◄───refers───   Gateway  ◄───parentRefs───      HTTPRoute ──► Service
   (which controller)            (listeners: ports, protocol,     (hostnames, matches,
   cluster-scoped                 hostnames, TLS, who may          filters, backendRefs)
                                  attach routes)                   GRPCRoute, TLSRoute ...
                                        ▲
                       ReferenceGrant ──┘ (lets a route/gateway reference objects in another namespace)
```

| Resource | Owner | Purpose |
|---|---|---|
| **GatewayClass** | Provider/infra | Names a controller implementation (like `IngressClass`) |
| **Gateway** | Cluster operator/platform team | A **listener** configuration: ports, protocols, hostnames, TLS certificates, and which namespaces' routes may attach. The controller provisions the proxy/LB for it |
| **HTTPRoute** | App team | Routing rules for HTTP(S): hostnames, matches, filters, backends |
| **GRPCRoute** | App team | gRPC routing (service/method matching) |
| **TLSRoute** | App team | SNI-based routing for TLS passthrough/termination (graduated to the standard channel in recent releases) |
| **TCPRoute / UDPRoute** | App team | L4 routing (experimental channel) |
| **ReferenceGrant** | Owner of the *target* namespace | Permits cross-namespace references (e.g., a route in `team-a` to a Service in `team-b`, or a Gateway to a Secret in another namespace) |
| **Policy attachments** (e.g. `BackendTLSPolicy`) | Varies | Standardized extension points for timeouts, TLS to backends, etc. |

**Release channels:** *Standard* (stable, GA/Beta features) and *Experimental* (alpha/new). Install the **Standard** channel CRDs unless you specifically need experimental features. Gateway API CRDs are **installed separately from Kubernetes**: you don't need to upgrade Kubernetes to get a newer Gateway API (check each release's minimum Kubernetes version). Many implementations (including Envoy Gateway's Helm chart) bundle the CRDs: don't install two copies from different sources.

### 8.7.3 A Gateway

```yaml
apiVersion: gateway.networking.k8s.io/v1
kind: Gateway
metadata:
  name: gw
  namespace: infra
spec:
  gatewayClassName: eg                  # which implementation
  listeners:
    - name: http
      protocol: HTTP
      port: 80
      allowedRoutes:
        namespaces:
          from: All                     # Same (default) | All | Selector
    - name: https
      protocol: HTTPS
      port: 443
      hostname: "*.example.com"
      tls:
        mode: Terminate
        certificateRefs:
          - name: wildcard-example-com  # Secret with the certificate
      allowedRoutes:
        namespaces:
          from: Selector
          selector:
            matchLabels: { gateway-access: "true" }
```

### 8.7.4 An HTTPRoute

```yaml
apiVersion: gateway.networking.k8s.io/v1
kind: HTTPRoute
metadata:
  name: shop
  namespace: team-shop
spec:
  parentRefs:                           # attach to this Gateway (optionally a specific listener)
    - name: gw
      namespace: infra
      sectionName: https
  hostnames: ["shop.example.com"]
  rules:
    - matches:                          # rule 1: header-based canary
        - headers:
            - { name: x-canary, value: "true" }
      backendRefs:
        - { name: shop-v2, port: 80 }
    - matches:                          # rule 2: path match + weighted split
        - path: { type: PathPrefix, value: /api }
      filters:
        - type: URLRewrite
          urlRewrite:
            path: { type: ReplacePrefixMatch, replacePrefixMatch: / }
      backendRefs:
        - { name: api-v1, port: 80, weight: 90 }
        - { name: api-v2, port: 80, weight: 10 }
    - backendRefs:                      # default rule: everything else
        - { name: shop-v1, port: 80 }
```

### 8.7.5 Matching and precedence

Within an HTTPRoute (and across routes attached to the same listener), the most specific match wins, in this order:

1. **Exact** path match
2. **Longest** prefix path match
3. Method match
4. Most header matches
5. Most query-parameter matches
(Ties across routes: oldest creation time, then alphabetical.)

Match types: `path` (`Exact`, `PathPrefix`, `RegularExpression` where supported), `headers` (`Exact`, optional regex), `queryParams`, `method`.

### 8.7.6 Filters (standard functionality instead of annotations)

| Filter | Does |
|---|---|
| `RequestHeaderModifier` / `ResponseHeaderModifier` | add / set / remove headers |
| `RequestRedirect` | HTTP redirect (scheme, hostname, port, path, `statusCode` 301/302), e.g., HTTP→HTTPS |
| `URLRewrite` | Rewrite hostname and/or path before forwarding |
| `RequestMirror` | Copy traffic to another backend (shadow testing) |
| `ExtensionRef` | Implementation-specific extensions |

Other route fields: `weight` on backends (traffic splitting), `timeouts`, `retry`-style features (maturing; implementation support varies).

**HTTP → HTTPS redirect, portably:**

```yaml
# Attached to the HTTP (port 80) listener
rules:
  - filters:
      - type: RequestRedirect
        requestRedirect:
          scheme: https
          statusCode: 301
```

### 8.7.7 Cross-namespace routing and safety

By default a Gateway only accepts routes from its **own namespace**. To share a Gateway:

1. The Gateway's `allowedRoutes` lists which namespaces may attach routes (`All` or a selector)
2. A route referencing a **Service in another namespace** needs a `ReferenceGrant` in the *Service's* namespace:

```yaml
apiVersion: gateway.networking.k8s.io/v1beta1
kind: ReferenceGrant
metadata:
  name: allow-shop-routes
  namespace: backend             # the namespace that OWNS the Service being referenced
spec:
  from:
    - group: gateway.networking.k8s.io
      kind: HTTPRoute
      namespace: team-shop
  to:
    - group: ""
      kind: Service
```

Without it, the route's `ResolvedRefs` condition shows `False` with reason `RefNotPermitted`.

### 8.7.8 Status and debugging

Gateway API objects report rich **status conditions**: your first debugging stop.

| Object | Condition | Meaning |
|---|---|---|
| GatewayClass | `Accepted` | Controller recognized the class |
| Gateway | `Accepted`, `Programmed` | Config valid / data plane configured; `status.addresses` shows the IP/hostname |
| Listener | `Accepted`, `Programmed`, `ResolvedRefs`, `Conflicted` | Per-listener health (e.g., missing TLS Secret → `ResolvedRefs=False`) |
| HTTPRoute (per parent) | `Accepted` | Attached to the parent (false: namespace not allowed, hostname mismatch, wrong `sectionName`) |
| HTTPRoute (per parent) | `ResolvedRefs` | Backends exist and are permitted (`BackendNotFound`, `RefNotPermitted`) |

```bash
kubectl get gatewayclass,gateway,httproute -A
kubectl describe httproute shop -n team-shop        # look at Status → Parents → Conditions
```

### 8.7.9 Ingress vs Gateway API

| Aspect | Ingress | Gateway API |
|---|---|---|
| Maturity | Stable, frozen | GA core, evolving |
| Role separation | One object | GatewayClass / Gateway / Routes (+ ReferenceGrant) |
| Advanced routing | Annotations (non-portable) | In the spec (headers, weights, filters) |
| Traffic splitting | Controller-specific | `backendRefs[].weight` |
| Redirects/rewrites | Annotations | Standard filters |
| Protocols | HTTP(S) | HTTP, gRPC, TLS, TCP/UDP |
| Cross-namespace | Awkward | Explicit (`allowedRoutes`, `ReferenceGrant`) |
| Status feedback | Minimal | Detailed conditions |
| Ecosystem | Huge, legacy | Growing, the direction of the project |
| Use today | Existing apps, simple routing | New builds; migrations |

**Migration:** the SIG-Network **ingress2gateway** tool can translate Ingress resources (including some controller-specific annotations) to Gateway API objects. Always review the output and test; annotation-based behavior (snippets, auth, custom rewrites) usually needs manual mapping.

---

## 8.8 Operating an Ingress/Gateway Layer

| Concern | Guidance |
|---|---|
| **High availability** | ≥ 2–3 proxy replicas; PodDisruptionBudget; anti-affinity/topology spread across nodes/zones (Chapters 14, 16) |
| **Scaling** | CPU-based or request-based HPA (Chapter 15); size for TLS handshakes |
| **Client IP** | Behind a cloud LB the proxy sees LB IPs: use `X-Forwarded-For`/PROXY protocol, and `externalTrafficPolicy: Local` where appropriate (Chapter 7) |
| **Timeouts and limits** | Idle/request timeouts, max body size, header limits, WebSocket/streaming settings |
| **Protocols** | HTTP/2, gRPC, WebSockets need explicit support/testing |
| **Security** | Patch the controller promptly; restrict who can create Ingress/Gateway/Route objects (RBAC); avoid free-form config snippets; set a **default certificate**; consider WAF/rate limiting; keep admin dashboards private |
| **Observability** | Access logs, metrics (latency, status codes), tracing; alert on 5xx rates and cert expiry (Chapters 25–26) |
| **Cost** | One shared LB per environment/tier; consolidate hostnames; split public/internal controllers |
| **Upgrades** | Treat controller + CRD upgrades like platform releases: test in staging; read release notes (especially Gateway API CRD upgrade notes) |
| **Backends** | Readiness probes matter: controllers only route to Ready endpoints; graceful shutdown prevents 502s during rollouts (Chapters 5–6) |

---

## 8.9 Hands-On Lab

> Uses `kind-dev`. We'll work in the `ch08` namespace.

```bash
mkdir -p ~/k8s-course/ch08 && cd ~/k8s-course/ch08
kubectl create namespace ch08
kubectl config set-context --current --namespace=ch08
helm version --short
```

### Lab 8.9.1 — Backends that show what they received

We use `traefik/whoami`, a tiny server that echoes the Pod name, request path, and headers (very useful for routing experiments). `WHOAMI_NAME` sets a label so we can tell apps apart.

```bash
for n in app1 app2 shop-v1 shop-v2; do
cat <<EOF | kubectl apply -f -
apiVersion: apps/v1
kind: Deployment
metadata:
  name: $n
  labels: { app: $n }
spec:
  replicas: 1
  selector:
    matchLabels: { app: $n }
  template:
    metadata:
      labels: { app: $n }
    spec:
      containers:
        - name: whoami
          image: traefik/whoami      # pin a version in real use
          env:
            - { name: WHOAMI_NAME, value: $n }
          ports:
            - { name: http, containerPort: 80 }
          readinessProbe:
            httpGet: { path: /health, port: http }
            periodSeconds: 3
---
apiVersion: v1
kind: Service
metadata:
  name: $n
spec:
  selector: { app: $n }
  ports:
    - { name: http, port: 80, targetPort: http }
EOF
done

kubectl rollout status deploy/app1 deploy/app2 deploy/shop-v1 deploy/shop-v2 2>/dev/null || \
  for d in app1 app2 shop-v1 shop-v2; do kubectl rollout status deploy/$d; done
kubectl get pods,svc
kubectl run client --image=curlimages/curl --restart=Never --command -- sleep 86400
kubectl wait --for=condition=Ready pod/client --timeout=60s
kubectl exec client -- curl -s http://app1/some/path       # shows Name: app1, Hostname, GET /some/path, headers
```

### Lab 8.9.2 — Install an Ingress controller (Traefik)

```bash
helm repo add traefik https://traefik.github.io/charts
helm repo update
helm install traefik traefik/traefik \
  --namespace traefik --create-namespace \
  --set service.type=ClusterIP \
  --wait

kubectl -n traefik get pods,svc
kubectl get ingressclass
```

We use `ClusterIP` plus `port-forward` so this works the same on every OS (on kind the Service would otherwise stay `<pending>` without MetalLB). In a **separate terminal** (leave it running):

```bash
kubectl -n traefik port-forward svc/traefik 8080:80 8443:443
```

Smoke test (no Ingress exists yet, so Traefik answers 404 itself):

```bash
curl -i http://localhost:8080/            # HTTP/1.1 404 Not Found, body "404 page not found"
```

> If your chart version creates a differently named IngressClass, use that name in the manifests below (`kubectl get ingressclass`).

### Lab 8.9.3 — Path-based routing (fan-out)

**`ingress-paths.yaml`**

```yaml
apiVersion: networking.k8s.io/v1
kind: Ingress
metadata:
  name: apps
spec:
  ingressClassName: traefik
  rules:
    - host: apps.local
      http:
        paths:
          - path: /app1
            pathType: Prefix
            backend:
              service: { name: app1, port: { number: 80 } }
          - path: /app2
            pathType: Prefix
            backend:
              service: { name: app2, port: { number: 80 } }
```

```bash
kubectl apply -f ingress-paths.yaml
kubectl get ingress apps
kubectl describe ingress apps

# The Host header selects the rule. We don't need DNS or /etc/hosts:
curl -s -H "Host: apps.local" http://localhost:8080/app1 | head -5
curl -s -H "Host: apps.local" http://localhost:8080/app2/deeper/path | head -5
curl -s -H "Host: apps.local" http://localhost:8080/app1x -i | head -3     # 404: Prefix matches whole path elements
curl -s -H "Host: other.local" http://localhost:8080/app1 -i | head -3      # 404: wrong host
curl -s http://localhost:8080/app1 -i | head -3                              # 404: no Host match
```

Notice in the `whoami` output that the backend sees the **full original path** (`GET /app1`). Plain Ingress doesn't strip the prefix. (Rewriting needs controller-specific features; Gateway API makes it standard.)

### Lab 8.9.4 — `pathType` experiments

```bash
cat <<'EOF' | kubectl apply -f -
apiVersion: networking.k8s.io/v1
kind: Ingress
metadata:
  name: pathtypes
spec:
  ingressClassName: traefik
  rules:
    - host: paths.local
      http:
        paths:
          - path: /exact
            pathType: Exact
            backend: { service: { name: app1, port: { number: 80 } } }
          - path: /prefix
            pathType: Prefix
            backend: { service: { name: app2, port: { number: 80 } } }
EOF
sleep 3
for p in /exact /exact/ /exact/more /prefix /prefix/ /prefix/more /prefixes; do
  printf "%-14s -> " $p
  curl -s -o /dev/null -w "%{http_code}  " -H "Host: paths.local" http://localhost:8080$p
  curl -s -H "Host: paths.local" http://localhost:8080$p | grep -m1 '^Name:' || echo
done
kubectl delete ingress pathtypes
```

Predict first: which return `Name: app1`, which `Name: app2`, which 404? (Answers: `/exact` → app1 only; `/prefix`, `/prefix/`, `/prefix/more` → app2; the rest 404.)

### Lab 8.9.5 — Name-based virtual hosting and a default backend

```bash
cat <<'EOF' | kubectl apply -f -
apiVersion: networking.k8s.io/v1
kind: Ingress
metadata:
  name: vhosts
spec:
  ingressClassName: traefik
  defaultBackend:
    service: { name: shop-v1, port: { number: 80 } }
  rules:
    - host: app1.local
      http:
        paths:
          - { path: /, pathType: Prefix, backend: { service: { name: app1, port: { number: 80 } } } }
    - host: app2.local
      http:
        paths:
          - { path: /, pathType: Prefix, backend: { service: { name: app2, port: { number: 80 } } } }
EOF
sleep 3
curl -s -H "Host: app1.local" http://localhost:8080/ | grep '^Name:'
curl -s -H "Host: app2.local" http://localhost:8080/ | grep '^Name:'
curl -s -H "Host: unknown.local" http://localhost:8080/ | grep '^Name:'      # default backend: shop-v1 (if your controller honors it)
```

Optionally use `/etc/hosts` instead of `-H`: add `127.0.0.1 app1.local app2.local apps.local` and use `http://app1.local:8080/`. Or `curl --resolve app1.local:8080:127.0.0.1 http://app1.local:8080/`.

### Lab 8.9.6 — The "Ingress does nothing" checklist

```bash
cat <<'EOF' | kubectl apply -f -
apiVersion: networking.k8s.io/v1
kind: Ingress
metadata:
  name: broken
spec:
  ingressClassName: nginx        # no such controller installed!
  rules:
    - host: broken.local
      http:
        paths:
          - { path: /, pathType: Prefix, backend: { service: { name: app1, port: { number: 80 } } } }
EOF
curl -s -i -H "Host: broken.local" http://localhost:8080/ | head -1      # 404: Traefik ignores it
kubectl get ingress broken                                                # ADDRESS empty
kubectl describe ingress broken | tail -5                                 # no controller events
kubectl patch ingress broken --type=merge -p '{"spec":{"ingressClassName":"traefik"}}'
sleep 3; curl -s -H "Host: broken.local" http://localhost:8080/ | grep '^Name:'
```

Also try: wrong backend Service name (Traefik returns **503**/**404** and logs a warning), wrong port number (502/503), a Service whose Pods aren't Ready (503). Check the controller's logs: `kubectl -n traefik logs deploy/traefik --tail=20`. Then clean up:

```bash
kubectl delete ingress broken vhosts
```

### Lab 8.9.7 — TLS termination with a self-signed certificate

```bash
openssl req -x509 -nodes -newkey rsa:2048 -days 365 \
  -keyout tls.key -out tls.crt \
  -subj "/CN=secure.local" -addext "subjectAltName=DNS:secure.local"

kubectl create secret tls secure-tls --cert=tls.crt --key=tls.key
kubectl get secret secure-tls -o jsonpath='{.type}{"\n"}'          # kubernetes.io/tls

cat <<'EOF' | kubectl apply -f -
apiVersion: networking.k8s.io/v1
kind: Ingress
metadata:
  name: secure
spec:
  ingressClassName: traefik
  tls:
    - hosts: ["secure.local"]
      secretName: secure-tls
  rules:
    - host: secure.local
      http:
        paths:
          - { path: /, pathType: Prefix, backend: { service: { name: app1, port: { number: 80 } } } }
EOF
sleep 3

# --resolve makes curl treat "secure.local" as 127.0.0.1:8443 while sending the right SNI/Host
curl -sk --resolve secure.local:8443:127.0.0.1 https://secure.local:8443/ | grep -E '^(Name|Host):'
# Inspect the certificate the server presents
curl -svk --resolve secure.local:8443:127.0.0.1 https://secure.local:8443/ 2>&1 | grep -E "subject:|issuer:|SSL connection|expire"
# Without -k curl rightly rejects the self-signed cert:
curl -s --resolve secure.local:8443:127.0.0.1 https://secure.local:8443/ ; echo "exit=$?"     # 60
# Trusting our own certificate explicitly:
curl -s --cacert tls.crt --resolve secure.local:8443:127.0.0.1 https://secure.local:8443/ | grep '^Name:'
```

### Lab 8.9.8 — Automate certificates with cert-manager (self-signed issuer)

```bash
helm install cert-manager oci://quay.io/jetstack/charts/cert-manager \
  --version v1.21.1 \
  --namespace cert-manager --create-namespace \
  --set crds.enabled=true \
  --wait

kubectl -n cert-manager get pods
kubectl get crd | grep cert-manager.io
```

(Use a current version from <https://cert-manager.io/docs/installation/helm/>.) Create an issuer and an Ingress that requests a certificate through the annotation:

```bash
cat <<'EOF' | kubectl apply -f -
apiVersion: cert-manager.io/v1
kind: ClusterIssuer
metadata:
  name: selfsigned
spec:
  selfSigned: {}
---
apiVersion: networking.k8s.io/v1
kind: Ingress
metadata:
  name: auto-tls
  annotations:
    cert-manager.io/cluster-issuer: selfsigned
spec:
  ingressClassName: traefik
  tls:
    - hosts: ["auto.local"]
      secretName: auto-local-tls
  rules:
    - host: auto.local
      http:
        paths:
          - { path: /, pathType: Prefix, backend: { service: { name: app2, port: { number: 80 } } } }
EOF

kubectl get clusterissuer
kubectl get certificate                       # auto-local-tls (created by the ingress-shim), READY should become True
kubectl wait --for=condition=Ready certificate/auto-local-tls --timeout=90s
kubectl get secret auto-local-tls
kubectl describe certificate auto-local-tls | sed -n '/Status:/,$p' | head -20     # Not After, Renewal Time

curl -svk --resolve auto.local:8443:127.0.0.1 https://auto.local:8443/ 2>&1 | grep -E "subject:|issuer:|^Name:"
```

Inspect the issuance machinery (this is where you debug real Let's Encrypt problems):

```bash
kubectl get certificaterequest,order,challenge 2>/dev/null
kubectl get secret auto-local-tls -o jsonpath='{.data.tls\.crt}' | base64 -d | openssl x509 -noout -subject -issuer -dates
```

Because the issuer is `selfSigned`, the subject and issuer match. With ACME (Let's Encrypt) you'd also see `Order` and `Challenge` objects. **Force a renewal** to see rotation:

```bash
kubectl get secret auto-local-tls -o jsonpath='{.metadata.resourceVersion}{"\n"}'
# Install cmctl (https://cert-manager.io/docs/reference/cmctl/) for: cmctl renew auto-local-tls
# Without cmctl: delete the Secret; cert-manager recreates it
kubectl delete secret auto-local-tls
sleep 10; kubectl get secret auto-local-tls                  # reissued
```

### Lab 8.9.9 — Gateway API with Envoy Gateway

First remove our Ingress objects so the two models don't confuse you (Traefik can stay installed):

```bash
kubectl delete ingress --all
```

Install Envoy Gateway. Its Helm chart installs the Gateway API CRDs **and** Envoy Gateway's own CRDs (so don't separately apply Gateway API CRDs from another source):

```bash
helm install eg oci://docker.io/envoyproxy/gateway-helm \
  --version v1.9.1 \
  -n envoy-gateway-system --create-namespace

kubectl wait --timeout=5m -n envoy-gateway-system deployment/envoy-gateway --for=condition=Available
kubectl get crd | grep gateway.networking.k8s.io
```

(Check <https://gateway.envoyproxy.io/docs/install/install-helm/> for the current version.) Now create a **GatewayClass**, a **Gateway**, and an **HTTPRoute**:

**`gateway.yaml`**

```yaml
apiVersion: gateway.networking.k8s.io/v1
kind: GatewayClass
metadata:
  name: eg
spec:
  controllerName: gateway.envoyproxy.io/gatewayclass-controller
---
apiVersion: gateway.networking.k8s.io/v1
kind: Gateway
metadata:
  name: gw
  namespace: ch08
spec:
  gatewayClassName: eg
  listeners:
    - name: http
      protocol: HTTP
      port: 80
```

**`route-basic.yaml`**

```yaml
apiVersion: gateway.networking.k8s.io/v1
kind: HTTPRoute
metadata:
  name: apps
  namespace: ch08
spec:
  parentRefs:
    - name: gw
  hostnames: ["apps.local"]
  rules:
    - matches:
        - path: { type: PathPrefix, value: /app1 }
      backendRefs:
        - { name: app1, port: 80 }
    - matches:
        - path: { type: PathPrefix, value: /app2 }
      backendRefs:
        - { name: app2, port: 80 }
```

```bash
kubectl apply -f gateway.yaml
kubectl get gatewayclass                                    # ACCEPTED: True
kubectl get gateway gw                                      # PROGRAMMED should become True; ADDRESS may stay empty on kind (no LB provider)
kubectl apply -f route-basic.yaml
kubectl get httproute apps
kubectl describe httproute apps | sed -n '/Status:/,$p'      # Accepted=True, ResolvedRefs=True
```

Envoy Gateway creates the proxy Deployment/Service in `envoy-gateway-system` for your Gateway. Find it and port-forward (use a **new terminal** or background it):

```bash
kubectl -n envoy-gateway-system get deploy,svc
export ENVOY_SERVICE=$(kubectl get svc -n envoy-gateway-system \
  --selector=gateway.envoyproxy.io/owning-gateway-namespace=ch08,gateway.envoyproxy.io/owning-gateway-name=gw \
  -o jsonpath='{.items[0].metadata.name}')
echo $ENVOY_SERVICE
kubectl -n envoy-gateway-system port-forward service/${ENVOY_SERVICE} 8888:80 &

curl -s -H "Host: apps.local" http://localhost:8888/app1 | grep -E '^(Name|GET)'
curl -s -H "Host: apps.local" http://localhost:8888/app2 | grep -E '^(Name|GET)'
curl -si -H "Host: apps.local" http://localhost:8888/nothing | head -1       # 404
```

If you ran `cloud-provider-kind` (Chapter 7), the Gateway gets a real `ADDRESS` and you can curl it directly.

### Lab 8.9.10 — Header matching, path rewrite, and header modification

```bash
cat <<'EOF' | kubectl apply -f -
apiVersion: gateway.networking.k8s.io/v1
kind: HTTPRoute
metadata:
  name: features
  namespace: ch08
spec:
  parentRefs: [{ name: gw }]
  hostnames: ["features.local"]
  rules:
    # 1. Header-based routing
    - matches:
        - headers: [{ name: x-team, value: blue }]
      backendRefs: [{ name: app1, port: 80 }]
    # 2. Strip a prefix before sending to the backend
    - matches:
        - path: { type: PathPrefix, value: /legacy }
      filters:
        - type: URLRewrite
          urlRewrite:
            path: { type: ReplacePrefixMatch, replacePrefixMatch: / }
        - type: RequestHeaderModifier
          requestHeaderModifier:
            add: [{ name: X-Routed-By, value: gateway-api }]
      backendRefs: [{ name: app2, port: 80 }]
    # 3. Redirect an old URL
    - matches:
        - path: { type: Exact, value: /old }
      filters:
        - type: RequestRedirect
          requestRedirect:
            path: { type: ReplaceFullPath, replaceFullPath: /legacy/new }
            statusCode: 301
    # 4. Default
    - backendRefs: [{ name: shop-v1, port: 80 }]
EOF
sleep 5
kubectl get httproute features -o jsonpath='{range .status.parents[0].conditions[*]}{.type}={.status} {.reason}{"\n"}{end}'

H='-H Host:features.local'
curl -s $H http://localhost:8888/anything | grep '^Name:'                                  # shop-v1 (default)
curl -s $H -H 'x-team: blue' http://localhost:8888/anything | grep '^Name:'                # app1 (header match)
curl -s $H http://localhost:8888/legacy/orders/42 | grep -E '^(Name|GET|X-Routed-By)'     # app2, GET /orders/42, header added
curl -si $H http://localhost:8888/old | grep -iE '^(HTTP|location)'                        # 301 + Location: .../legacy/new
```

Compare with Lab 8.9.3: all of this is **in the spec**, with no annotations.

### Lab 8.9.11 — Weighted traffic splitting (canary)

```bash
cat <<'EOF' | kubectl apply -f -
apiVersion: gateway.networking.k8s.io/v1
kind: HTTPRoute
metadata:
  name: canary
  namespace: ch08
spec:
  parentRefs: [{ name: gw }]
  hostnames: ["shop.local"]
  rules:
    - backendRefs:
        - { name: shop-v1, port: 80, weight: 90 }
        - { name: shop-v2, port: 80, weight: 10 }
EOF
sleep 5
for i in $(seq 1 100); do curl -s -H Host:shop.local http://localhost:8888/ | grep -m1 '^Name:'; done | sort | uniq -c
```

Expect roughly 90/10 (not exact). Shift traffic by editing weights, one `kubectl apply` away:

```bash
kubectl patch httproute canary --type=json -p '[
 {"op":"replace","path":"/spec/rules/0/backendRefs/0/weight","value":50},
 {"op":"replace","path":"/spec/rules/0/backendRefs/1/weight","value":50}]'
sleep 3
for i in $(seq 1 100); do curl -s -H Host:shop.local http://localhost:8888/ | grep -m1 '^Name:'; done | sort | uniq -c
```

Compare this with Chapter 6's replica-ratio canary: weights are independent of replica counts, and the split is **per request**.

### Lab 8.9.12 — Cross-namespace routing and `ReferenceGrant`

```bash
kubectl create namespace ch08-backend
kubectl -n ch08-backend create deployment secret-app --image=traefik/whoami --port=80
kubectl -n ch08-backend set env deployment/secret-app WHOAMI_NAME=secret-app
kubectl -n ch08-backend expose deployment secret-app --port=80
kubectl -n ch08-backend rollout status deployment/secret-app

cat <<'EOF' | kubectl apply -f -
apiVersion: gateway.networking.k8s.io/v1
kind: HTTPRoute
metadata:
  name: cross-ns
  namespace: ch08
spec:
  parentRefs: [{ name: gw }]
  hostnames: ["cross.local"]
  rules:
    - backendRefs:
        - { name: secret-app, namespace: ch08-backend, port: 80 }
EOF
sleep 4
kubectl get httproute cross-ns -o jsonpath='{range .status.parents[0].conditions[*]}{.type}={.status} {.reason}{"\n"}{end}'
# ResolvedRefs=False RefNotPermitted
curl -si -H Host:cross.local http://localhost:8888/ | head -1                 # 500 (invalid backend) or similar

cat <<'EOF' | kubectl apply -f -
apiVersion: gateway.networking.k8s.io/v1beta1
kind: ReferenceGrant
metadata:
  name: allow-ch08-routes
  namespace: ch08-backend
spec:
  from:
    - group: gateway.networking.k8s.io
      kind: HTTPRoute
      namespace: ch08
  to:
    - group: ""
      kind: Service
EOF
sleep 4
kubectl get httproute cross-ns -o jsonpath='{range .status.parents[0].conditions[*]}{.type}={.status} {.reason}{"\n"}{end}'
curl -s -H Host:cross.local http://localhost:8888/ | grep '^Name:'            # secret-app
```

Delete the `ReferenceGrant` and watch the route stop working again: the **owner of the target namespace** is always in control. (If `v1beta1` is rejected by your installed version, use the API version that `kubectl api-resources | grep referencegrant` shows.)

### Lab 8.9.13 — (Optional) HTTPS listener on the Gateway

Reuse the `secure-tls` Secret from Lab 8.9.7 (it lives in `ch08`, the same namespace as the Gateway):

```bash
kubectl patch gateway gw --type=json -p '[{"op":"add","path":"/spec/listeners/-","value":{
  "name":"https","protocol":"HTTPS","port":443,"hostname":"secure.local",
  "tls":{"mode":"Terminate","certificateRefs":[{"name":"secure-tls"}]}}}]'
kubectl get gateway gw -o jsonpath='{range .status.listeners[*]}{.name}: {range .conditions[*]}{.type}={.status} {end}{"\n"}{end}'

cat <<'EOF' | kubectl apply -f -
apiVersion: gateway.networking.k8s.io/v1
kind: HTTPRoute
metadata:
  name: secure
  namespace: ch08
spec:
  parentRefs: [{ name: gw, sectionName: https }]
  hostnames: ["secure.local"]
  rules:
    - backendRefs: [{ name: app1, port: 80 }]
EOF

kubectl -n envoy-gateway-system port-forward service/${ENVOY_SERVICE} 9443:443 &
sleep 2
curl -sk --resolve secure.local:9443:127.0.0.1 https://secure.local:9443/ | grep '^Name:'
```

**Break it on purpose:** change the Secret name in `certificateRefs` to a non-existent one and read the listener conditions (`ResolvedRefs=False`, `InvalidCertificateRef`). Fix it again.

### Lab 8.9.14 — Clean up

```bash
kill %1 %2 2>/dev/null; pkill -f "port-forward" 2>/dev/null   # stop background port-forwards (and the one in your other terminal)
kubectl delete namespace ch08 ch08-backend
kubectl delete gatewayclass eg
helm uninstall eg -n envoy-gateway-system && kubectl delete namespace envoy-gateway-system
helm uninstall cert-manager -n cert-manager && kubectl delete namespace cert-manager
helm uninstall traefik -n traefik && kubectl delete namespace traefik
kubectl config set-context --current --namespace=default
kubectl get crd | grep -E "gateway.networking|cert-manager|traefik|envoy"      # CRDs may remain; delete them if you want a clean cluster
```

---

## 8.10 Common Pitfalls and Troubleshooting

| Symptom | Likely cause | What to check / fix |
|---|---|---|
| Ingress created, nothing happens, `ADDRESS` empty | No controller, wrong/missing `ingressClassName`, controller ignoring the class | `kubectl get ingressclass`; add `ingressClassName`; check controller logs |
| **404** from the proxy | No rule matched host/path; wrong `Host` header; `pathType` mismatch | `kubectl describe ingress`; test with explicit `Host`; remember `Prefix` matches whole path elements |
| **404 from the backend app** | Backend doesn't know the prefix (no rewrite) | Add a rewrite (Gateway API `URLRewrite`; controller-specific annotation for Ingress) or serve under the prefix |
| **502 Bad Gateway** | Backend refused/reset connection: wrong port, app crashed, protocol mismatch (HTTP vs HTTPS vs gRPC backend) | Check Service `targetPort`, Pod logs, endpoint readiness |
| **503 Service Unavailable** | No Ready endpoints for the Service; Service not found | `kubectl get endpointslice`, readiness probes, Service name/namespace |
| **504 Gateway Timeout** | Backend too slow; proxy timeout too low | Tune route/proxy timeouts; fix slow backend |
| TLS: browser warns / `x509: certificate signed by unknown authority` | Self-signed/staging cert; wrong CN/SAN; missing intermediate | Use a trusted issuer in production; include full chain; check SANs |
| Default/fake certificate served | Secret missing/wrong namespace/wrong type; host not in `tls.hosts`; SNI not sent | `kubectl get secret -o jsonpath='{.type}'`; Secret must be in the Ingress's namespace |
| cert-manager `Certificate` stuck `Not Ready` | Issuer misconfigured; ACME challenge unreachable; DNS-01 credentials; rate limits | `kubectl describe certificate`, then `certificaterequest`, `order`, `challenge`; cert-manager logs |
| HTTP-01 challenge fails | Domain not publicly reachable on :80, redirect/auth blocks `/.well-known/acme-challenge`, wrong ingress class in solver | Test the URL from outside; adjust solver `ingressClassName`; use DNS-01 |
| Redirect loop (HTTP↔HTTPS) | TLS terminated at an upstream LB but the app/ingress thinks it's HTTP | Trust/respect `X-Forwarded-Proto`; configure redirect at one layer only |
| Client IP shows LB/node IP | NAT/SNAT at LB or `externalTrafficPolicy: Cluster` | Use PROXY protocol/`X-Forwarded-For`; `externalTrafficPolicy: Local` |
| Gateway `Programmed=False` / no address | Controller not running, LB provider missing (kind) | `kubectl describe gateway`; use a LB provider (MetalLB, cloud-provider-kind) or port-forward |
| HTTPRoute `Accepted=False` | Wrong `parentRefs`/`sectionName`, namespace not allowed by listener, hostname mismatch with the listener | `kubectl describe httproute` → conditions and messages |
| HTTPRoute `ResolvedRefs=False` | Backend Service missing, wrong port, or missing `ReferenceGrant` | Create the Service/grant; verify port numbers |
| CRD errors applying Gateway API objects | CRDs missing, mixed channels/versions, or conflicting installs | `kubectl get crd \| grep gateway`; install one consistent source (standard channel); use `--server-side` for large CRDs |
| WebSockets/gRPC/long uploads fail | Idle timeout, body size limit, HTTP/2 not enabled | Check proxy settings and route timeouts |
| Config changes seem ignored | Cached DNS, stale port-forward to a restarted Pod, controller lag | Re-run port-forward; check controller logs and status |
| After migrating from ingress-nginx: behavior differs | Annotations (rewrite, snippets, auth, canary) don't translate | Map each annotation to Gateway API filters/policies; test each route |

**Debugging flow for "my route doesn't work":**

```
1. Is the controller running?                 kubectl get pods -n <controller-ns>
2. Is the route/ingress accepted?             kubectl describe ingress|httproute (events / status conditions)
3. Does the backend work without the proxy?   kubectl port-forward svc/<name> 8081:80 ; curl localhost:8081
4. Does the Service have Ready endpoints?     kubectl get endpointslice -l kubernetes.io/service-name=<name>
5. Does the proxy route correctly?            curl -v -H "Host: <host>" http://<proxy>/<path>   (status code tells which layer)
6. TLS problems?                              curl -v --resolve ... https://... ; inspect cert, SNI, Secret type/namespace
7. Read the controller/proxy logs and access logs.
```

---

## 8.11 Exercises

### Exercise 1 — Concept check
1. What's the difference between an Ingress resource and an Ingress controller? What happens if you create an Ingress without a controller?
2. Why does one shared Ingress/Gateway usually cost less than one `LoadBalancer` Service per app?
3. For paths `Prefix /api` and `Exact /api/health`, which rule wins for `/api/health`? For `/apiary`?
4. Why was ingress-nginx's retirement important for platform teams, and what should they do?
5. Name three things you can express in HTTPRoute that need annotations with Ingress.
6. Who typically owns GatewayClass, Gateway, and HTTPRoute?
7. What does `ReferenceGrant` protect against?
8. What are TLS termination, re-encryption, and passthrough?

### Exercise 2 — Write an Ingress
Write one Ingress for these requirements (use any controller class): `www.example.com/` → `web`; `www.example.com/api` → `api`; `admin.example.com/` → `admin` (TLS with Secret `admin-tls`); anything else → `notfound`. Explain what pathType you chose for each path and why.

### Exercise 3 — Debug the 404/502/503 triad
Using the Lab 8.9 setup, deliberately produce each of these and explain the cause and how you proved it: (a) a 404 from the proxy; (b) a 503 because there are no Ready endpoints; (c) a 502/503 caused by the wrong Service port; (d) a response that works from the proxy but shows the app returning 404 because of a missing prefix rewrite.

### Exercise 4 — Gateway API rewrite
Convert Lab 8.9.3's Ingress (`/app1`, `/app2`) into an HTTPRoute that **strips the prefix** so the backend sees `/` or the remaining path. Prove it with `whoami`'s `GET` line.

### Exercise 5 — Progressive delivery with weights
Create a route with `shop-v1` at 100%. Write a shell script that shifts traffic 100/0 → 90/10 → 50/50 → 0/100 in stages, pausing 5 seconds and printing the observed distribution (30 requests) after each step. Include the rollback command.

### Exercise 6 — Multi-team Gateway
Create namespaces `team-a` and `team-b`, each with its own app and HTTPRoute, attached to one shared Gateway in namespace `infra` that allows routes only from namespaces labeled `gateway-access=true`. Demonstrate: (a) the route in an unlabeled namespace is `Accepted=False`; (b) after labeling, it works; (c) a route that claims `hostnames` outside what the listener allows is rejected (give the listener a `hostname: "*.teams.local"`).

### Exercise 7 — cert-manager with a CA issuer
Replace the self-signed issuer with a **CA issuer**: (1) create a self-signed root CA `Certificate` (`isCA: true`) in the `cert-manager` namespace; (2) create a `ClusterIssuer` of type `ca` using the resulting Secret; (3) request a certificate for `ca-test.local` through an Ingress annotation; (4) verify with `curl --cacert` using the CA from the Secret that the connection validates **without `-k`**.

### Exercise 8 — Redirect HTTP to HTTPS
With the Gateway having both an HTTP (80) and HTTPS (443) listener, write the HTTPRoute(s) so that port 80 requests receive a 301 to HTTPS while HTTPS requests reach the app. Explain why `sectionName` matters here.

### Exercise 9 — Migration planning (analysis)
You inherit a cluster running ingress-nginx with 60 Ingress objects, several using `rewrite-target`, `proxy-body-size`, `auth-url`, and `canary` annotations. Write a migration plan: inventory, choosing a Gateway API implementation, tooling (ingress2gateway), mapping each annotation, parallel run strategy, DNS cutover with rollback, and testing. List the risks.

### Exercise 10 — Challenge: A route doctor
Write `route-doctor <httproute> [namespace]` that prints: the parent Gateway(s) and their `Programmed` status and address; each condition of the route per parent with reason/message; for every `backendRef`, whether the Service exists, whether it has Ready EndpointSlices, and (for cross-namespace refs) whether a matching `ReferenceGrant` exists; and a final "diagnosis" line with the most likely problem.

---

## 8.12 Exercise Solutions

<details>
<summary><strong>Solution 1 — Concept check</strong></summary>

1. The **resource** is configuration (rules in etcd); the **controller** is software that watches those resources and configures a proxy that actually handles traffic. Without a controller, the Ingress is stored but nothing routes.
2. All hostnames/apps share one load balancer and public IP instead of paying for one per Service; routing to many Services happens in the shared proxy.
3. `/api/health`: the **Exact** rule wins. `/apiary`: neither matches, because Prefix `/api` matches whole path elements only.
4. Upstream no longer ships fixes (including security fixes) after March 2026, so continued use accumulates risk. Teams should inventory usage, pick Gateway API (or another maintained controller), map annotations, run in parallel, and cut over.
5. Any three of: header/query/method matching, weighted traffic splitting, redirects, URL rewrites, header modification, request mirroring, timeouts, gRPC routing.
6. GatewayClass: infrastructure provider; Gateway: cluster/platform operators; HTTPRoute: application teams.
7. It stops one namespace from referencing (and thereby exposing or consuming) another namespace's Services/Secrets without that namespace owner's explicit consent.
8. **Termination:** proxy decrypts and forwards plaintext. **Re-encryption:** decrypts, then opens a new TLS connection to the backend. **Passthrough:** forwards the encrypted stream untouched, routing by SNI.
</details>

<details>
<summary><strong>Solution 2 — Write an Ingress</strong></summary>

```yaml
apiVersion: networking.k8s.io/v1
kind: Ingress
metadata: { name: site }
spec:
  ingressClassName: traefik
  defaultBackend:
    service: { name: notfound, port: { number: 80 } }
  tls:
    - hosts: ["admin.example.com"]
      secretName: admin-tls
  rules:
    - host: www.example.com
      http:
        paths:
          - { path: /api, pathType: Prefix, backend: { service: { name: api, port: { number: 80 } } } }
          - { path: /,    pathType: Prefix, backend: { service: { name: web, port: { number: 80 } } } }
    - host: admin.example.com
      http:
        paths:
          - { path: /, pathType: Prefix, backend: { service: { name: admin, port: { number: 80 } } } }
```
`Prefix` for `/` and `/api` so sub-paths work (`/api/v1/users`); the longest-prefix rule makes `/api` beat `/`. `Exact` would be wrong here because it matches only the single path.
</details>

<details>
<summary><strong>Solution 3 — 404/502/503 triad</strong></summary>

(a) Request with a host or path no rule matches (`curl -H Host:nope.local ...`) → proxy's own `404 page not found`; prove with `kubectl describe ingress` (no such rule) and the lack of `whoami` output.
(b) Scale a backend to 0 (`kubectl scale deploy/app1 --replicas=0`) or break its readiness → **503**; prove with `kubectl get endpointslice -l kubernetes.io/service-name=app1` (no ready endpoints) and the proxy logs.
(c) Point the Ingress backend to the wrong Service port (e.g., 8080) → **502/503** (connection refused or unknown port); prove by `kubectl port-forward svc/app1 8081:80` working while `:8080` fails.
(d) Route `/legacy` to the backend without a rewrite → whoami shows `GET /legacy/...` but an app expecting `/` returns 404; prove by comparing `curl` through the proxy and directly to the Service, then fix with `URLRewrite` (Gateway API) or the controller's rewrite mechanism.
</details>

<details>
<summary><strong>Solution 4 — Gateway API rewrite</strong></summary>

```yaml
apiVersion: gateway.networking.k8s.io/v1
kind: HTTPRoute
metadata: { name: apps-rewrite, namespace: ch08 }
spec:
  parentRefs: [{ name: gw }]
  hostnames: ["apps.local"]
  rules:
    - matches: [{ path: { type: PathPrefix, value: /app1 } }]
      filters:
        - type: URLRewrite
          urlRewrite: { path: { type: ReplacePrefixMatch, replacePrefixMatch: / } }
      backendRefs: [{ name: app1, port: 80 }]
    - matches: [{ path: { type: PathPrefix, value: /app2 } }]
      filters:
        - type: URLRewrite
          urlRewrite: { path: { type: ReplacePrefixMatch, replacePrefixMatch: / } }
      backendRefs: [{ name: app2, port: 80 }]
```
`curl -H Host:apps.local http://localhost:8888/app1/orders/7 | grep ^GET` → `GET /orders/7 HTTP/1.1`.
(Delete the earlier `apps` route first, or use a different hostname, to avoid overlapping rules.)
</details>

<details>
<summary><strong>Solution 5 — Progressive delivery with weights</strong></summary>

```bash
#!/usr/bin/env bash
set -euo pipefail
ROUTE=canary; HOST=shop.local; URL=http://localhost:8888/
set_weights() {
  kubectl patch httproute $ROUTE --type=json -p "[
    {\"op\":\"replace\",\"path\":\"/spec/rules/0/backendRefs/0/weight\",\"value\":$1},
    {\"op\":\"replace\",\"path\":\"/spec/rules/0/backendRefs/1/weight\",\"value\":$2}]"
}
sample() { for i in $(seq 1 30); do curl -s -H "Host: $HOST" $URL | grep -m1 '^Name:'; done | sort | uniq -c; }
for step in "100 0" "90 10" "50 50" "0 100"; do
  set -- $step
  echo "== v1=$1 v2=$2"; set_weights $1 $2; sleep 5; sample; sleep 5
done
echo "Rollback: kubectl patch httproute $ROUTE --type=json -p '[{\"op\":\"replace\",\"path\":\"/spec/rules/0/backendRefs/0/weight\",\"value\":100},{\"op\":\"replace\",\"path\":\"/spec/rules/0/backendRefs/1/weight\",\"value\":0}]'"
```
(A weight of 0 sends no traffic to that backend; in practice add metrics checks between steps, which is what Argo Rollouts/Flagger automate, Chapter 24.)
</details>

<details>
<summary><strong>Solution 6 — Multi-team Gateway</strong></summary>

```yaml
apiVersion: gateway.networking.k8s.io/v1
kind: Gateway
metadata: { name: shared, namespace: infra }
spec:
  gatewayClassName: eg
  listeners:
    - name: http
      protocol: HTTP
      port: 80
      hostname: "*.teams.local"
      allowedRoutes:
        namespaces:
          from: Selector
          selector: { matchLabels: { gateway-access: "true" } }
```
Each team's HTTPRoute uses `parentRefs: [{ name: shared, namespace: infra }]` and hostnames like `a.teams.local`, `b.teams.local`.
(a) Without the label: `kubectl describe httproute -n team-a` → `Accepted=False` (`NotAllowedByListeners`). (b) `kubectl label ns team-a gateway-access=true` → `Accepted=True`. (c) A route with `hostnames: ["evil.example.com"]` → `Accepted=False` (`NoMatchingListenerHostname`), because no listener hostname intersects.
</details>

<details>
<summary><strong>Solution 7 — cert-manager with a CA issuer</strong></summary>

```yaml
apiVersion: cert-manager.io/v1
kind: ClusterIssuer
metadata: { name: selfsigned-bootstrap }
spec: { selfSigned: {} }
---
apiVersion: cert-manager.io/v1
kind: Certificate
metadata: { name: my-root-ca, namespace: cert-manager }
spec:
  isCA: true
  commonName: my-root-ca
  secretName: my-root-ca-secret
  privateKey: { algorithm: ECDSA, size: 256 }
  issuerRef: { name: selfsigned-bootstrap, kind: ClusterIssuer }
---
apiVersion: cert-manager.io/v1
kind: ClusterIssuer
metadata: { name: my-ca }
spec:
  ca: { secretName: my-root-ca-secret }
```
Ingress annotation `cert-manager.io/cluster-issuer: my-ca`, host `ca-test.local`, `secretName: ca-test-tls`.
Verify:
```bash
kubectl -n cert-manager get secret my-root-ca-secret -o jsonpath='{.data.ca\.crt}' | base64 -d > ca.crt
curl -s --cacert ca.crt --resolve ca-test.local:8443:127.0.0.1 https://ca-test.local:8443/ | grep '^Name:'
```
It validates without `-k` because the leaf was issued by the CA you now trust. (If `ca.crt` is empty in your version, use `tls.crt` from the root CA Secret.)
</details>

<details>
<summary><strong>Solution 8 — Redirect HTTP to HTTPS</strong></summary>

```yaml
apiVersion: gateway.networking.k8s.io/v1
kind: HTTPRoute
metadata: { name: redirect, namespace: ch08 }
spec:
  parentRefs: [{ name: gw, sectionName: http }]       # only the port-80 listener
  hostnames: ["secure.local"]
  rules:
    - filters:
        - type: RequestRedirect
          requestRedirect: { scheme: https, statusCode: 301 }
---
apiVersion: gateway.networking.k8s.io/v1
kind: HTTPRoute
metadata: { name: secure, namespace: ch08 }
spec:
  parentRefs: [{ name: gw, sectionName: https }]      # only the port-443 listener
  hostnames: ["secure.local"]
  rules:
    - backendRefs: [{ name: app1, port: 80 }]
```
`sectionName` binds each route to one listener; without it a route attaches to *every* matching listener, so the redirect route would also catch HTTPS traffic and loop.
</details>

<details>
<summary><strong>Solution 9 — Migration planning (sample)</strong></summary>

1. **Inventory:** list all Ingresses (`kubectl get ingress -A -o yaml`), group by annotation usage, TLS secrets, hostnames, and traffic volume; identify owners.
2. **Choose an implementation:** evaluate conformance and features needed (auth, rate limiting, rewrites, WebSockets, gRPC), operational fit, cloud integration, support.
3. **Translate:** run `ingress2gateway` for a first draft; manually map annotations: `rewrite-target` → `URLRewrite`; `proxy-body-size`/timeouts → route/policy settings of the chosen implementation; `auth-url` → external-auth policy/extension; `canary` → `backendRefs` weights or header matches.
4. **Parallel run:** deploy the new Gateway with a separate load balancer; replay/mirror traffic, test with `Host` headers and synthetic checks; compare responses and metrics.
5. **Cutover:** lower DNS TTLs in advance, shift DNS gradually (weighted records) from the old LB to the new; keep the old stack warm for rollback.
6. **Cleanup:** remove ingress-nginx and Ingress objects, rotate any credentials exposed via snippets, update docs/runbooks.
**Risks:** annotation behaviors without direct equivalents, subtle regex/path-matching differences, TLS/cert and SNI differences, header/IP forwarding changes, timeouts, limits (body size), WebSocket/gRPC behavior, loss of observability dashboards, and team training.
</details>

<details>
<summary><strong>Solution 10 — Route doctor (sketch)</strong></summary>

```bash
route-doctor() {
  local r="${1:?route}" ns="${2:-$(kubectl config view --minify -o jsonpath='{..namespace}')}"; ns="${ns:-default}"
  echo "== HTTPRoute $ns/$r"
  kubectl -n "$ns" get httproute "$r" -o jsonpath='{range .status.parents[*]}parent={.parentRef.name} ({.parentRef.namespace}){"\n"}{range .conditions[*]}  {.type}={.status} {.reason}: {.message}{"\n"}{end}{end}'

  for p in $(kubectl -n "$ns" get httproute "$r" -o jsonpath='{range .spec.parentRefs[*]}{.namespace}/{.name}{"\n"}{end}' | sed "s#^/#$ns/#"); do
    gns=${p%/*}; gn=${p#*/}
    echo "== Gateway $gns/$gn"
    kubectl -n "$gns" get gateway "$gn" -o jsonpath='class={.spec.gatewayClassName} addr={.status.addresses[*].value}{"\n"}{range .status.conditions[*]}  {.type}={.status} {.reason}{"\n"}{end}'
  done

  echo "== Backends"
  kubectl -n "$ns" get httproute "$r" -o jsonpath='{range .spec.rules[*].backendRefs[*]}{.namespace}{" "}{.name}{" "}{.port}{"\n"}{end}' | sort -u | while read -r bns bn bp; do
    bns=${bns:-$ns}; [ -z "$bn" ] && continue
    if ! kubectl -n "$bns" get svc "$bn" >/dev/null 2>&1; then echo "  $bns/$bn: Service NOT FOUND"; continue; fi
    ready=$(kubectl -n "$bns" get endpointslice -l kubernetes.io/service-name="$bn" -o jsonpath='{range .items[*].endpoints[*]}{.conditions.ready}{"\n"}{end}' | grep -c true)
    echo "  $bns/$bn:$bp  ready endpoints=$ready"
    [ "$ready" -eq 0 ] && echo "  HINT: no Ready endpoints (selector? readiness?)"
    if [ "$bns" != "$ns" ]; then
      g=$(kubectl -n "$bns" get referencegrant -o jsonpath="{range .items[?(@.spec.from[0].namespace=='$ns')]}{.metadata.name}{end}" 2>/dev/null)
      [ -z "$g" ] && echo "  HINT: cross-namespace ref without a ReferenceGrant in $bns" || echo "  ReferenceGrant: $g"
    fi
  done
}
```
Add a final summary by scanning for `Accepted=False`, `ResolvedRefs=False`, or `Programmed=False` and printing the matching hint.
</details>

---

## 8.13 Quick Reference Cheat Sheet

```yaml
# ---------- Ingress ----------
apiVersion: networking.k8s.io/v1
kind: Ingress
metadata: { name: NAME, annotations: { cert-manager.io/cluster-issuer: ISSUER } }
spec:
  ingressClassName: CLASS
  defaultBackend: { service: { name: SVC, port: { number: 80 } } }
  tls: [{ hosts: ["host.example.com"], secretName: host-tls }]
  rules:
    - host: host.example.com
      http:
        paths:
          - { path: /api, pathType: Prefix|Exact, backend: { service: { name: SVC, port: { number: 80 } } } }
```

```yaml
# ---------- Gateway API ----------
apiVersion: gateway.networking.k8s.io/v1
kind: GatewayClass
metadata: { name: CLASS }
spec: { controllerName: <implementation-controller-name> }
---
kind: Gateway
metadata: { name: gw, namespace: infra }
spec:
  gatewayClassName: CLASS
  listeners:
    - { name: http,  protocol: HTTP,  port: 80,  allowedRoutes: { namespaces: { from: Same|All|Selector } } }
    - { name: https, protocol: HTTPS, port: 443, hostname: "*.example.com",
        tls: { mode: Terminate, certificateRefs: [{ name: cert-secret }] } }
---
kind: HTTPRoute
metadata: { name: route }
spec:
  parentRefs: [{ name: gw, namespace: infra, sectionName: https }]
  hostnames: ["app.example.com"]
  rules:
    - matches: [{ path: { type: PathPrefix, value: /api }, headers: [{ name: x-env, value: beta }], method: GET }]
      filters:
        - { type: URLRewrite, urlRewrite: { path: { type: ReplacePrefixMatch, replacePrefixMatch: / } } }
        - { type: RequestHeaderModifier, requestHeaderModifier: { add: [{ name: X-Foo, value: bar }] } }
        - { type: RequestRedirect, requestRedirect: { scheme: https, statusCode: 301 } }
      backendRefs: [{ name: svc-v1, port: 80, weight: 90 }, { name: svc-v2, port: 80, weight: 10 }]
---
kind: ReferenceGrant            # (apiVersion: gateway.networking.k8s.io/v1beta1) in the TARGET namespace
spec:
  from: [{ group: gateway.networking.k8s.io, kind: HTTPRoute, namespace: team-a }]
  to:   [{ group: "", kind: Service }]
```

```bash
# ---------- Commands ----------
kubectl get ingressclass,ingress -A
kubectl describe ingress NAME
kubectl get gatewayclass,gateway,httproute,referencegrant -A
kubectl describe httproute NAME                       # status → parents → conditions
kubectl get gateway NAME -o jsonpath='{.status.addresses[*].value}'
curl -v -H "Host: app.example.com" http://<proxy>/path
curl -v --resolve app.example.com:8443:127.0.0.1 https://app.example.com:8443/
kubectl create secret tls NAME --cert=tls.crt --key=tls.key
kubectl get certificate,certificaterequest,order,challenge
kubectl describe certificate NAME
helm repo add traefik https://traefik.github.io/charts
helm install eg oci://docker.io/envoyproxy/gateway-helm --version <ver> -n envoy-gateway-system --create-namespace
helm install cert-manager oci://quay.io/jetstack/charts/cert-manager --version <ver> -n cert-manager --create-namespace --set crds.enabled=true
```

**Status codes at the edge:** `404` no route matched · `502` backend connection failed/protocol mismatch · `503` no Ready endpoints · `504` backend timeout · `301/308` redirect.

---

## 8.14 Chapter Summary

- Services are L4; **Ingress** and **Gateway API** add **L7** routing (hosts, paths, headers), TLS termination, and a shared entry point so you don't need one load balancer per app.
- An Ingress/Gateway/Route object is **configuration only**: a **controller** (with a proxy **data plane**) must implement it. **`ingress-nginx` was retired in March 2026**; don't deploy it, and plan migrations away from it.
- **Ingress** handles hosts, paths (`Exact`/`Prefix`/`ImplementationSpecific`), default backends, and TLS; everything else is non-portable annotations. It is **frozen**.
- **Gateway API** is the successor: **GatewayClass** (implementation), **Gateway** (listeners, TLS, who may attach), **HTTPRoute/GRPCRoute/TLSRoute** (app routing), **ReferenceGrant** (cross-namespace consent). Header matching, weighted splits, redirects, rewrites, and mirroring are **in the spec**, and status conditions make debugging far easier.
- **TLS:** terminate at the edge with `kubernetes.io/tls` Secrets; automate issuance and renewal with **cert-manager** (Issuer/ClusterIssuer, Certificate; ACME HTTP-01/DNS-01; staging before production).
- Operate the layer like production software: replicas and PDBs, resource limits, client-IP handling, timeouts, observability, and prompt security patching.
- Debug from the outside in: status code → route/Ingress acceptance → Service endpoints → backend → TLS/Secrets → controller logs.

---

## 8.15 Self-Assessment Quiz

**1.** You apply an Ingress to a new cluster and nothing happens. What's the most likely reason?
A) The Service is ClusterIP  B) No Ingress controller is installed (or class mismatch)  C) The Pod has no labels  D) DNS is down

**2.** With rules `Prefix /api`, which request path does **not** match?
A) `/api`  B) `/api/`  C) `/api/users`  D) `/apiary`

**3.** What does HTTP 503 from the proxy typically mean?

**4.** Which Gateway API object defines ports, protocols, and TLS certificates?
A) GatewayClass  B) Gateway  C) HTTPRoute  D) ReferenceGrant

**5.** How do you split 90/10 traffic between two Services in Gateway API?

**6.** A route in namespace `a` references a Service in namespace `b` and shows `ResolvedRefs=False (RefNotPermitted)`. What do you need to create, and where?

**7.** Why should you test cert-manager against Let's Encrypt **staging** first?

**8.** What status of the project's most popular community Ingress controller changed in March 2026?

**9.** Which TLS mode lets the proxy route by SNI without decrypting traffic?
A) Termination  B) Re-encryption  C) Passthrough

**10.** Why does `sectionName` matter in `parentRefs`?

**11.** True or false: Gateway API CRDs ship with every Kubernetes cluster by default.

**12.** An Ingress works over HTTP but HTTPS shows the controller's default certificate. Name two likely causes.

<details>
<summary><strong>Answers</strong></summary>

1. **B**.
2. **D**: `Prefix` matches whole path elements.
3. There are no Ready endpoints for the backend Service (or the Service can't be resolved).
4. **B**.
5. One rule with two `backendRefs` and weights `90` and `10`.
6. A `ReferenceGrant` in namespace **`b`** (the target's namespace) allowing HTTPRoutes from `a` to reference Services.
7. Staging has generous rate limits and doesn't count against production limits; misconfigurations won't get you rate-limited or banned.
8. **ingress-nginx** was retired (no more upstream releases or security fixes).
9. **C**.
10. It binds the route to a specific listener (e.g., only the HTTP or only the HTTPS listener); otherwise it attaches to all matching listeners.
11. **False**: you install them separately (or via your implementation's chart/your provider).
12. The TLS Secret is missing, in the wrong namespace, or not of type `kubernetes.io/tls`; the host isn't listed under `tls.hosts`; the client isn't sending SNI/the right hostname; wrong Ingress class.
</details>

---

## 8.16 Further Reading

- Ingress: <https://kubernetes.io/docs/concepts/services-networking/ingress/>
- Ingress controllers (list of alternatives): <https://kubernetes.io/docs/concepts/services-networking/ingress-controllers/>
- Gateway API documentation: <https://gateway-api.sigs.k8s.io/>
- Gateway API implementations and conformance: <https://gateway-api.sigs.k8s.io/implementations/>
- Gateway API releases (CRD install YAML, release notes): <https://github.com/kubernetes-sigs/gateway-api/releases>
- Migrating from Ingress to Gateway API: <https://gateway-api.sigs.k8s.io/guides/migrating-from-ingress/> and the `ingress2gateway` project
- Ingress NGINX retirement statement (Kubernetes blog, Jan 2026): <https://kubernetes.io/blog/2026/01/29/ingress-nginx-statement/>
- Envoy Gateway quickstart: <https://gateway.envoyproxy.io/docs/tasks/quickstart/>
- Traefik on Kubernetes: <https://doc.traefik.io/traefik/getting-started/kubernetes/>
- cert-manager docs (installation, ACME, issuers): <https://cert-manager.io/docs/>
- Let's Encrypt (challenge types, rate limits, staging): <https://letsencrypt.org/docs/>
- MetalLB (LoadBalancer for bare metal/kind): <https://metallb.io/>

---

## Cleanup Checklist (before Chapter 9)

- [ ] Background `port-forward` processes stopped
- [ ] Namespaces `ch08` and `ch08-backend` deleted; `eg` GatewayClass removed
- [ ] Helm releases `traefik`, `eg`, and `cert-manager` uninstalled (or deliberately kept)
- [ ] Context namespace back to `default`
- [ ] You can explain the difference between an Ingress resource, an Ingress controller, and a Gateway
- [ ] Manifests saved in `~/k8s-course/ch08/`

**Next up → Chapter 9: Configuration Management (ConfigMaps and Secrets)**
