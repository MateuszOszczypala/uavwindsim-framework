# Licence of the city maps

The files in this folder (`*.npz` voxel maps and `*.json` metadata of Warsaw, London,
Vienna, New York, Chicago, São Paulo, Singapore and Osaka) are **not** covered by the MIT
licence of the uavwindsim code.

They are derived from the buildings theme (types `building` and `building_part`) of
**Overture Maps Foundation release 2026-12-16.0**, which Overture distributes under the
**Open Database License (ODbL) 1.0**. The maps are therefore a Derivative Database made
available under the same licence:

> Contains information from Overture Maps (release 2026-12-16.0), which is made available
> under the Open Database License (ODbL) 1.0: https://opendatacommons.org/licenses/odbl/1-0/
>
> © OpenStreetMap contributors, Overture Maps Foundation

The building features come mostly from OpenStreetMap; a few come from Microsoft Global ML
Building Footprints, Google Open Buildings, Esri Community Maps and an East Asian building
dataset (Zenodo record 8174931), as listed per map under `source.feature_sources` in the
metadata. Overture accepts these sources under ODbL or a compatible licence such as
CC BY 4.0; see https://docs.overturemaps.org/attribution for the attribution of each source.

**Using the maps.** You may use, share and adapt them under ODbL 1.0. Figures, videos,
simulation results and other Produced Works made from them must carry the notice
"© OpenStreetMap contributors, Overture Maps Foundation". A changed or extended map that you
distribute must again be offered under ODbL 1.0.

The maps are a simplified model (flat-roofed prisms on flat terrain, 1 m voxels, some
heights estimated) for simulation research; they are not suitable for navigation or for
any safety-of-flight decision.
