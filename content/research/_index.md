---
title: "Research"
draft: false
type: 'bookcase'
bookcase_list_sections: true
bookcase_list_pages: true
math: true
---

## Research Interests
My research centers on Quantum Network Routing and Resource Scheduling. I design intelligent control planes that utilize Deep Reinforcement Learning (DRL) to navigate physical constraints like fidelity decay and entanglement swapping. By moving beyond static routing methodologies, I develop dynamic, fidelity-aware algorithms that enable scalable, multi-request pathfinding for the future Quantum Internet. A few of my specific interests include:

- Routing and resource scheduling in quantum networks
- Entanglement generation, caching and swapping
- Quantum network deployment and repeater placement
- Multi-agent and deep reinforcement learning for networked systems
- Quantum error correction (QEC)
- Quantum key distribution

---

## Current Research
**Quantum Error Correction (ongoing):** I am currently working on quantum error correction, building on my background in quantum networks and reinforcement learning.

---

## Dissertation
**[Scalable Quantum Network Routing through Reinforcement Learning and Resource Optimization](https://mavmatrix.uta.edu/cse_dissertations2/20/)** (Ph.D., UT Arlington, 2026). The dissertation moves from heuristic repeater placement, through entanglement caching and proactive swapping, to QuRA: fidelity-aware routing with a single-agent variant (QuRA-Seq) for scarce entanglement and a multi-agent QMIX-based variant (QuRA-Hive) for capacity-limited, high-demand networks.

---

## Projects
- **QuRA-Hive: Multi-Agent Parallel Routing in Quantum Networks**: Cooperative multi-agent reinforcement learning (QMIX) for routing many concurrent requests under link-capacity limits.
  - [Project page](/projects/parqura)

- **Adaptive Entanglement Generation (AEG)** (ACM SIGCOMM QuNet '26): A resource management framework that uses Reinforcement Learning to intelligently select which links to entangle and cache for future use.
  - [Project page](/projects/aeg)

- **QuRA: Reinforcement Learning Based Routing** (IEEE CCNC '26): A fidelity-aware routing algorithm using Deep Q-Learning to optimize entanglement distribution in quantum networks, achieving up to 90% higher success rates than traditional methods.
  - [Project page](/projects/qura)

- **Proactive Entanglement Swapping** (QCNC '24): A framework that enhances quantum routing protocols (REPS and SEER) by caching unused entanglements and using Deep Q-Learning to proactively swap links on high-demand segments, improving connection success rates by up to 61%.
  - [Project page](/projects/pes)

- **GHZ-Based Quantum Key Distribution** (QCNC '24; extended preprint 2026): Proposed and simulated a novel QKD scheme that transmits only a single qubit to establish multi-bit keys using Multi-Qubit Greenberger-Horne-Zeilinger (GHZ) states.
  - [Project page](/projects/ghz)

- **Scalable Quantum Repeater Deployment Modeling** (IEEE LCN '23): Created heuristic algorithms (Multi-Center and Single-Center Approaches) to determine optimal locations for quantum repeaters in large-scale networks like SURFnet and ESnet.
  - [Project page](/projects/heuristic)