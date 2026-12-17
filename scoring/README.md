# Scoring controller source

These unmodified source files document the nine official results from `agent-1`. The [two other entries](../official/other_attempts.json) are recorded separately. This directory excludes the `agent-2` solver (`0a0cf7e`). The [offline solver](../agentsem/) and its tests use the earlier practice implementation. They never import or exercise this directory. The live system required the organizers’ [Python client](https://github.com/daguiam/semtwin-hackathon), their competition server and an operator key. The archive excludes credentials, live run orchestration, official observations and submitted values. These files cannot replay official scores.

## Which code ran

- [2aa77a3/agentsem](2aa77a3/agentsem/) contains the common source for the eight tasks other than pillar angle. Start with [fast_start.py](2aa77a3/agentsem/fast_start.py). It dispatches by task after column alignment. For example, the two wire searches use [asic.py](2aa77a3/agentsem/asic.py) and [wire_focus.py](2aa77a3/agentsem/wire_focus.py). The acquisition path used paired requests with an initial probe. Particle position, particle between electrodes and the two wire tasks used ranged calibration. The other four used projected calibration. Both wire tasks used 8-bit streaming and the other six used 16-bit streaming.
- [b1871cf/agentsem](b1871cf/agentsem/) gives the three replacement files for the accepted official pillar angle measurement. They change the angle measurement and acquisition sequence. The remaining files are common to both revisions.
- [pillar/adapter.py](pillar/adapter.py) selects the angle procedure. [grid.py](pillar/grid.py) controls the series of up to nine sites. [pillar_burst.py](pillar/pillar_burst.py) measures each site and combines the results. [halo_span.py](pillar/halo_span.py) converts the halo width into an angle. The accepted run used the midpoint of two estimates from six usable pillars. It used projected calibration and 16-bit images.

The development package also contained separate practice, evaluation and display tools. Their presence in the snapshot does not imply they ran during scoring. Five of the original 50 files are omitted from the shared base. The files `server.py` and `langfuse_export.py` refer to local credential locations, `harbor_experience_notes.json` links to private development runs and `harbor_proxy.py` names a separate test identity. `harbor_export.py` contains a contact address. No source was rewritten to remove those references. Imports of omitted modules and external session helpers are unresolved here.

## How to check the files

Run `sha256sum -c SHA256SUMS` from this directory. The [file manifest](SHA256SUMS) lists the SHA-256 of every supplied source file. The short revision identifiers belong to the development repository. The series in [official/results.json](../official/results.json) identifies the revision used on each task.

For each of the nine runs by `agent-1` we checked that the trace SHA-256 equals the ledger digest and that the controller identity in the opening record matches the original development package. The controller identity hashes each Python filename and its bytes in filename order, as defined in [episode.py](2aa77a3/agentsem/episode.py). The additional pillar files were checked against the frozen acquisition manifest separately.

| Revision | SHA-256 of complete Python package at run time |
|---|---|
| 2aa77a3 | `d67da6d366c5b9c335d1014cbb4605842666e785a8bc3f9c2dc63fb8856030fa` |
| b1871cf | `0a32565ce15176bcd1b3bc22592f5dc077660c499c86643219cedcdf977f586a` |

These package identities include the omitted Python files. They cannot be reconstructed from this subset. The ledger digests identify private traces. They cannot by themselves prove which source ran or reconstruct the official observations.
