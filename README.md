# uBPF-based Network Intrusion Detection and Prevention Systems Empowered by Machine Learning Algorithms

This repository is based on our papers published in Computer Networks and Proceedings of IEEE International Conference on Computer Communications Workshops.

```
@article{HARA2027112868,
title = {uBPF-based Network Intrusion Detection and Prevention Systems empowered by machine learning algorithms},
journal = {Computer Networks},
volume = {292},
pages = {112868},
year = {2027},
issn = {1389-1286},
doi = {https://doi.org/10.1016/j.comnet.2026.112868},
url = {https://www.sciencedirect.com/science/article/pii/S1389128626008807},
author = {Takanori Hara and Shoji Kasahara},
keywords = {extended Berkeley Packet Filter (eBPF), userspace BPF (uBPF), Network Intrusion Detection and Prevention Systems (NIDPSs), eXpress Data Path (XDP), AF_XDP, Data Plane Development Kit (DPDK)},
abstract = {Network Intrusion Detection and Prevention Systems (NIDPSs) play a crucial role in identifying and blocking malicious traffic. In-kernel NIDPSs leveraging extended Berkeley Packet Filter (eBPF) have achieved high detection performance and throughput by operating directly in kernel space. However, eBPF-based NIDPSs face portability challenges across diverse runtime environments, limiting their deployment on kernel-bypassing frameworks such as AF_XDP and the Data Plane Development Kit (DPDK). In this paper, we propose a userspace BPF (uBPF)-based NIDPS empowered by machine learning (ML) algorithms and integrate it with kernel-bypassing frameworks to achieve portability across diverse runtime environments while accurately and efficiently detecting and preventing Distributed Denial of Service (DDoS) attacks. We evaluate the proposed NIDPSs from both DDoS detection performance and packet processing performance perspectives. Evaluation results demonstrate that the proposed NIDPS achieves high classification performance for DDoS detection, while enabling the same uBPF-based detection logic to operate across different packet processing frameworks. Moreover, the uBPF-based NIDPSs running on the DPDK data plane achieve packet processing rates 3.38–8.60× higher than the evaluated in-kernel NIDPS implementations.}
}
```

```
@INPROCEEDINGS{11571593,
  author={Hara, Takanori and Kasahara, Shoji},
  booktitle={IEEE INFOCOM 2026 - IEEE Conference on Computer Communications}, 
  title={Practicality Analysis of eBPF/uBPF-based Network Intrusion Detection and Prevention Systems for Distributed Denial of Service Attacks}, 
  year={2026},
  volume={},
  number={},
  pages={1-6},
  keywords={Kernel;Programming;Fluid flow;Printing;Signal detection;Training;Fixed-point arithmetic;Band-pass filters;Planing;Radio frequency;extended Berkeley Packet Filter (eBPF);userspace BPF (uBPF);network intrusion detection and prevention systems (NIDPSs);eXpress Data Path (XDP);AF_XDP;Data Plane Development Kit (DPDK)},
  doi={10.1109/INFOCOM59046.2026.11571593}}
```
- [1] T. Hara and S. Kasahara, “uBPF-based Network Intrusion Detection and Prevention Systems Empowered by Machine Learning Algorithms,” Computer Networks, vol. 292, pp. 112868:1-112868:13, Jan. 2027. doi: [10.1016/j.comnet.2026.112868](https://doi.org/10.1016/j.comnet.2026.112868).
- [2] T. Hara and S. Kasahara, "Practicality Analysis of eBPF/uBPF-based Network Intrusion Detection and Prevention Systems for Distributed Denial of Service Attacks," IEEE INFOCOM 2026 - IEEE Conference on Computer Communications, Tokyo, Japan, 2026, pp. 1-6, doi: [10.1109/INFOCOM59046.2026.11571593](https://doi.org/10.1109/INFOCOM59046.2026.11571593).
