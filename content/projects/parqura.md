---
title: "QuRA-Hive: Multi-Agent Parallel Routing in Quantum Networks"
date: 2026-08-01
summary: "Cooperative multi-agent reinforcement learning (QMIX) for fidelity-aware routing of many concurrent requests in capacity-limited quantum networks."
tags: ["Quantum Networks", "Multi-Agent Reinforcement Learning", "Quantum Routing"]
---

## Overview
QuRA-Hive extends [QuRA](/projects/qura) from one routing agent to many. When a quantum network is busy, many requests compete for the same scarce entanglement and link capacity, and routing them one at a time leaves throughput on the table. QuRA-Hive makes these routing decisions in parallel with cooperating agents trained using QMIX, while keeping end-to-end fidelity above each request's threshold.

## Where it fits
QuRA-Hive is the final contribution of my Ph.D. dissertation, [*Scalable Quantum Network Routing through Reinforcement Learning and Resource Optimization*](https://mavmatrix.uta.edu/cse_dissertations2/20/). It complements QuRA-Seq, the single-agent, hop-by-hop variant for settings where entanglement is scarce. Across grid and real-world topologies, the methods improve scalability, runtime and throughput while enforcing fidelity constraints.

