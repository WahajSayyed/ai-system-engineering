# Kubernetes: Beginner to Advanced — Chapter List

Each chapter will contain: **Theory** (concepts + diagrams), **Hands-on commands**, **Exercises** (with solutions), **Common pitfalls / troubleshooting**, **Quick-reference cheat sheet**, and a **Summary + quiz**.

---

## Part 1 — Foundations

### Chapter 1: Introduction to Containers and Kubernetes
- Why containers; VMs vs containers
- Docker refresher: images, containers, registries, Dockerfile
- Problems Kubernetes solves (scaling, self-healing, rollouts)
- Kubernetes history, ecosystem, and CNCF landscape

### Chapter 2: Kubernetes Architecture
- Control plane: API server, etcd, scheduler, controller manager
- Node components: kubelet, kube-proxy, container runtime (containerd, CRI-O)
- Add-ons: DNS (CoreDNS), dashboard, metrics
- How a request flows through the cluster

### Chapter 3: Setting Up a Local Environment
- Installing kubectl
- Local clusters: minikube, kind, k3d (Docker Desktop option)
- Cluster contexts and kubeconfig
- Your first cluster health checks

### Chapter 4: kubectl Essentials and the Declarative Model
- Imperative vs declarative
- YAML anatomy: apiVersion, kind, metadata, spec, status
- `kubectl get/describe/apply/delete/logs/exec/explain`
- Output formats, JSONPath, labels and selectors, namespaces
- kubectl productivity: aliases, autocompletion, dry-run

---

## Part 2 — Core Workloads

### Chapter 5: Pods
- Pod lifecycle and phases
- Multi-container pods: sidecar, init containers, ephemeral containers
- Resource requests and limits
- Probes: liveness, readiness, startup
- Restart policies

### Chapter 6: ReplicaSets and Deployments
- ReplicaSet mechanics
- Deployments: rolling updates, rollbacks, revision history
- Deployment strategies: RollingUpdate vs Recreate
- Scaling manually

### Chapter 7: Services and Networking Basics
- Service types: ClusterIP, NodePort, LoadBalancer, ExternalName
- Endpoints and EndpointSlices
- Service discovery and cluster DNS
- kube-proxy modes (iptables/IPVS)

### Chapter 8: Ingress and Gateway API
- Ingress concepts and controllers (NGINX, Traefik)
- Path and host routing, TLS termination
- Gateway API (GatewayClass, Gateway, HTTPRoute)
- Cert-manager and Let's Encrypt

### Chapter 9: Configuration Management
- ConfigMaps and Secrets
- Environment variables vs mounted volumes
- Immutable configs, updating configs safely
- Secret encryption at rest, external secret managers overview

### Chapter 10: Namespaces, Labels, Annotations, and Organization
- Multi-tenancy basics
- Label selectors and well-known labels
- ResourceQuotas and LimitRanges

---

## Part 3 — Storage and Stateful Workloads

### Chapter 11: Volumes and Persistent Storage
- emptyDir, hostPath, projected volumes
- PersistentVolumes, PersistentVolumeClaims
- StorageClasses and dynamic provisioning
- Access modes, reclaim policies, volume expansion, snapshots

### Chapter 12: StatefulSets
- Stable identity and ordered deployment
- Headless services
- Running databases (PostgreSQL/MySQL/Redis example)
- Backup and restore patterns

### Chapter 13: DaemonSets, Jobs, and CronJobs
- Node-level agents with DaemonSets
- Batch workloads: Jobs, parallelism, completions, backoff
- CronJobs and scheduling gotchas

---

## Part 4 — Scheduling and Scaling

### Chapter 14: Scheduling Deep Dive
- How the scheduler works
- nodeSelector, node affinity, pod affinity/anti-affinity
- Taints and tolerations
- Topology spread constraints
- Priority classes and preemption

### Chapter 15: Autoscaling
- Horizontal Pod Autoscaler (HPA) with metrics-server
- Vertical Pod Autoscaler (VPA)
- Cluster Autoscaler and Karpenter overview
- KEDA event-driven autoscaling

### Chapter 16: Resource Management and QoS
- Requests/limits in depth, QoS classes
- Eviction, OOMKilled, CPU throttling
- Pod Disruption Budgets
- Node pressure and capacity planning

---

## Part 5 — Security

### Chapter 17: Authentication, Authorization, and RBAC
- Users, groups, ServiceAccounts
- Roles, ClusterRoles, bindings
- Auditing access with `kubectl auth can-i`
- OIDC integration overview

### Chapter 18: Workload and Cluster Security
- SecurityContext, Pod Security Standards/Admission
- Network Policies
- Image security: scanning, signing, private registries, imagePullSecrets
- Runtime security (seccomp, AppArmor, Falco overview)
- CIS benchmarks and hardening

### Chapter 19: Policy and Admission Control
- Admission controllers, validating/mutating webhooks
- ValidatingAdmissionPolicy
- OPA Gatekeeper and Kyverno

---

## Part 6 — Networking Deep Dive

### Chapter 20: Cluster Networking Internals
- Kubernetes network model, CNI plugins (Calico, Cilium, Flannel)
- Pod-to-pod and pod-to-service traffic
- DNS internals and troubleshooting
- eBPF and Cilium overview

### Chapter 21: Service Mesh
- Sidecar vs ambient mesh
- Istio and Linkerd basics
- mTLS, traffic splitting, retries, observability

---

## Part 7 — Packaging and Delivery

### Chapter 22: Helm
- Charts, values, templates, releases
- Writing your own chart
- Chart repositories, hooks, testing

### Chapter 23: Kustomize and Configuration Strategies
- Bases and overlays, patches
- Managing multiple environments
- Helm vs Kustomize

### Chapter 24: CI/CD and GitOps
- Building and pushing images in CI
- GitHub Actions/GitLab CI to Kubernetes
- GitOps with Argo CD and Flux
- Progressive delivery: blue/green, canary, Argo Rollouts

---

## Part 8 — Observability and Operations

### Chapter 25: Logging and Monitoring
- Metrics: Prometheus, Grafana, Alertmanager
- Logging: Fluent Bit, Loki, EFK/ELK
- kube-state-metrics, node-exporter

### Chapter 26: Tracing and Observability
- OpenTelemetry
- Distributed tracing (Jaeger/Tempo)
- SLIs, SLOs, alerting strategy

### Chapter 27: Troubleshooting and Debugging
- Systematic debugging workflow
- CrashLoopBackOff, ImagePullBackOff, Pending, OOMKilled, networking failures
- `kubectl debug`, ephemeral containers, events, node debugging
- Common exam-style failure scenarios

---

## Part 9 — Cluster Administration

### Chapter 28: Building a Cluster with kubeadm
- Provisioning nodes, container runtime, kubeadm init/join
- Installing a CNI
- Certificates and PKI

### Chapter 29: Cluster Maintenance
- Upgrading clusters safely
- Draining and cordoning nodes
- etcd backup and restore
- Certificate rotation, high availability control planes

### Chapter 30: Managed Kubernetes (EKS, GKE, AKS)
- Comparison and trade-offs
- Provisioning with CLI and Terraform
- IAM/workload identity, load balancers, cost basics

---

## Part 10 — Advanced Topics

### Chapter 31: Custom Resources and Operators
- CRDs and controllers
- Operator pattern, Operator SDK / kubebuilder
- Using popular operators (Prometheus, cert-manager, databases)

### Chapter 32: Extending Kubernetes
- Writing controllers with client-go
- Kubernetes API deep dive: watch, informers, server-side apply
- Scheduler and device plugins, CSI/CNI/CRI interfaces

### Chapter 33: Multi-Cluster, Multi-Tenancy, and Scale
- Multi-cluster patterns, federation, Cluster API
- vcluster and namespace-based tenancy
- Performance and scalability limits

### Chapter 34: Cost Optimization and FinOps
- Rightsizing, spot instances, bin-packing
- Kubecost/OpenCost

### Chapter 35: Special Workloads
- Running ML/GPU workloads (device plugins, NVIDIA operator)
- Serverless on Kubernetes (Knative)
- WebAssembly and edge (k3s)

---

## Part 11 — Capstone and Career

### Chapter 36: Capstone Projects
- Project 1: Deploy a 3-tier app with Helm, Ingress, TLS
- Project 2: Full GitOps pipeline with monitoring and autoscaling
- Project 3: Production-grade hardened cluster with policies and backups

### Chapter 37: Certification and Interview Prep
- CKAD, CKA, CKS exam guides and practice labs
- Common interview questions and scenarios
- Cheat sheets and further resources

---

## Appendices
- **A:** kubectl cheat sheet
- **B:** YAML templates for all major resources
- **C:** Glossary
- **D:** Recommended tools (k9s, Lens, kubectx/kubens, stern)
- **E:** Further reading and communities
