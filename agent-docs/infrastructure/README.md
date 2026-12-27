# Infrastructure

These pages cover the images, the rollout servers, the EP transport and the clusters Halo runs on.

- [Docker](docker.md): the training and rollout-server images, their launch recipe, what is inside, how to build them, the environment baked into them and the registry pins.
- [Rollout servers](rollout-servers.md): weight sync, adapter sync, server patches, the flags that are required and which families each engine serves, for the vLLM 0.32.0 and SGLang 0.5.22 containers and the vLLM build that serves Inkling 2.
- [DeepEP](deepep.md): the all-to-all kernels that Expert Parallelism requires, how to build them, their rank-uniform knobs, how to size their buffers, their transport backends and cross-node EP over EFA.
- [Ray cluster](ray.md): the actor pool that runs async GRPO rollouts, its lifecycle, how to size it, how to run it on multiple nodes and how to monitor it.
- [Continuous Integration](ci.md): the hosted gates, the self-hosted CPU and GPU tiers, the Hub seed and the contribution gate.
- [AWS authentication](aws-auth.md): optional credentials for S3 datasets and a private ECR registry.
- [SkyPilot](skypilot.md): how to provision multi-node EP on AWS (EFA) and Nebius (InfiniBand).
- [Nomad](nomad.md): batch job specs for an existing Nomad cluster, covering GPU devices, the scratch volume and multi-node rendezvous.
- [RunPod](runpod.md): a manual runbook for a multi-node EP run on RunPod InfiniBand pods.
