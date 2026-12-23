# NavID — Supplemental Material

Supplemental material for **“NavID: Augmenting In-Memory Navigation Graphs with Compact ID Pages for Disk-Based Vector Search.”**

NavID is a **Regular Research Paper**. This package is external supplemental material, not an appendix or an extended version of the paper. It contains only the implementation snapshot, experiment configuration, and aggregate result data kept for this artifact.

## Contents

```text
NavID-Supplemental/
├── README.md
├── configs/main_100m.json
├── results/          # 21 aggregate CSV tables
└── source/           # 13 NavID-specific implementation files
```

### `source/`

The snapshot covers ID-page construction, resident page structures, progressive navigation, page scanning, adaptive width, and online search integration.

| Files | Role |
| --- | --- |
| `apps/build_resident_pq_pages_streaming.cpp` | Offline ID-page construction entry point |
| `apps/search_navid.cpp` | Online NavID search entry point |
| `include/pq_flash_index.h` | Integration with the disk index |
| `include/resident_pq_pages.h` | ID-page structures, scoring, and parameters |
| `include/resident_pbsp.h`, `include/resident_pbsp_trace.h`, `src/resident_pbsp_search.inc` | Search pipeline, page scanning, feedback, and adaptive-width state |
| `include/progressive_nav_search.h`, `include/resident_nav_cq_probe.h` | Progressive navigation expansion and candidate probing |
| `include/nav_graph.h`, `include/vamana_graph_view.h`, `include/fullprecision_fbin_view.h`, `include/bounded_pqid_input.h` | Navigation-graph and full-precision input helpers |

### `configs/main_100m.json`

Formal cross-thread baseline configuration for SIFT100M, DEEP100M, and SPACEV100M: 64-degree disk graph built with `L_build=150`; 0.5% navigation anchors; 512-ID pages; initial `mem_L=10` with `+6` increments; one startup page; 64-ID scan chunks; in-flight width from 8 to 32; threads `{1, 8, 16, 24, 32, 48, 60}`; per-dataset `L` grids. Top-10 retrieval uses squared L2 on Linux `io_uring` with SQPOLL disabled.

The formal experiments use a dual-socket Intel Xeon Gold 6530 server (64 physical cores, 128 logical CPUs, about 125 GiB RAM), a 7.68 TB Intel SSDPF2KX076TZ NVMe SSD, and Ubuntu 24.04 LTS with ext4.

### `results/`

The tables are aggregate measurements from the authors' experiment exports. They cover five public datasets—SIFT100M, DEEP100M, SPACEV100M, SIFT1B, and wiki-all—and use Recall@10 as the accuracy metric. Dataset files and ground truth are not redistributed.

| Group | Files |
| --- | --- |
| Main and generality | `main_cross_thread_l_sweeps.csv`, `main_recall_matched.csv`, `starling_bnf_l_sweeps.csv`, `starling_bnf_recall_matched.csv`, `wiki_all_l_sweep.csv`, `wiki_all_recall_matched.csv`, `sift1b_t32_l_sweep.csv` |
| Design analyses | `navigation_fraction_sweep.csv`, `navigation_fraction_recall_matched.csv`, `reachability_summary.csv`, `gt10_equal_budget.csv`, `gt10_coverage.csv`, `ideal_vs_actual.csv` |
| I/O and supply | `io_at_recall.csv`, `id_supply_t32_deep100m_summary.csv`, `sift100m_id_supply_t32_summary.csv` |
| Component ablation | `component_ablation_sweep.csv`, `component_ablation_recall_matched.csv`, `component_ablation_plan.csv` |
| Page-capacity sweep | `page_capacity_sweep.csv`, `page_capacity_recall_matched.csv` |

Tables report available fields among Recall@10, mean latency, QPS, P99 latency, graph I/O per query, physical graph read bytes per query, and search I/O stall time. Column names vary with the original export. Equal-recall rows are linearly interpolated between adjacent measured `L` points bracketing the target; values are not extrapolated. Batch-specific run-selection fields are retained.

`sift1b_t32_l_sweep.csv` contains the 59 measured `status=ok` rows from the SIFT1B export; one unresolved empty placeholder row was omitted. `io_at_recall.csv` is the actual 30-row four-dataset export.

## Reuse scope

This is an inspectable source and aggregate-evidence snapshot, not a standalone build tree. The NavID files depend on common DiskANN/PipeANN headers, build files, baseline systems, datasets, ground truth, disk indexes, per-query outputs, experiment drivers, and plotting scripts that are not included here. Accordingly, this directory supports code inspection and review of the reported aggregate measurements, but not independent compilation, rerunning the experiments, or regenerating the figures. The complete source tree and runnable environment are required for a full rebuild or rerun.

The datasets used by the experiments are public: SIFT from BigANN, DEEP from Yandex Research, SPACEV from Microsoft's SPACEV1B release, and wiki-all from the RAPIDS/RAFT archive.
