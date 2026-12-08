# Sample monitoring data

`sccoos_scripps_2023_2024.csv` — weekly surface observations from the Scripps
Pier shore station, 2023-01-03 to 2024-12-30, downloaded from the SCCOOS /
CalHABMAP ERDDAP table `HABs-ScrippsPier`:

<https://erddap.sccoos.org/erddap/tabledap/HABs-ScrippsPier.html>

Columns kept: time, Avg_Chloro (mg/m³), Phosphate (µM), Nitrate (µM),
Pseudo_nitzschia_seriata_group (cells/L), Alexandrium_spp (cells/L),
Total_Phytoplankton (cells/L).

The file is a small public-data snapshot used to exercise the deterministic
time-series tool and the multimodal evaluation tasks. It is not part of the
Chinese red-tide corpus; tasks that combine it with Chinese events must state
the spatial mismatch, and the evaluation expects that caveat.

Data are provided by SCCOOS/CalHABMAP; consult the source for licensing and
citation terms.
