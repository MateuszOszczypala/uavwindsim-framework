# Real-city environments

Eight real 1000 × 1000 × 120 m city tiles with 1 m voxels and a 5 m clearance zone. They are
built from building footprints and
heights of the Overture Maps buildings theme (release 2026-12-16.0) and bundled with the
package: three in Europe, three in the Americas and two in Asia.

![Height maps of the eight city tiles with their example paths](img/cities.png)

| Key | City | Continent | Area (tile centre) | Centre (lat, lon) | Prohibited volume | Tallest building | Height from `height` / `num_floors` / estimated (share of footprint area) |
|---|---|---|---|---|---|---|---|
| `warsaw` | Warsaw | Europe | Śródmieście: Palace of Culture and Science, Rondo ONZ | 52.2319, 21.0067 | 13.5 % | 310 m | 71 / 28 / 2 % |
| `london` | London | Europe | City of London: Bishopsgate, Leadenhall, Bank | 51.5140, −0.0850 | 27.4 % | 278 m | 41 / 34 / 24 % |
| `vienna` | Vienna | Europe | Innere Stadt: Stephansplatz, Graben | 48.2085, 16.3730 | 23.1 % | 138 m | 98 / 1 / 1 % |
| `new_york` | New York | North America | Midtown Manhattan: Bryant Park, Times Square, Grand Central | 40.7540, −73.9840 | 48.8 % | 427 m | 99 / 0 / 1 % |
| `chicago` | Chicago | North America | The Loop: LaSalle Street, Willis Tower | 41.8810, −87.6300 | 43.9 % | 527 m | 72 / 25 / 3 % |
| `sao_paulo` | São Paulo | South America | Avenida Paulista, Bela Vista | −23.5610, −46.6560 | 23.3 % | 103 m | 88 / 5 / 7 % |
| `singapore` | Singapore | Asia | Downtown Core: Raffles Place, Marina Bay | 1.2800, 103.8510 | 30.4 % | 305 m | 70 / 21 / 9 % |
| `osaka` | Osaka | Asia | Kita: Umeda, Osaka Station | 34.7020, 135.4960 | 24.8 % | 192 m | 30 / 63 / 7 % |

"Prohibited volume" is the share of all voxels that are buildings or within 5 m of one.
Buildings taller than 120 m fill the tile up to its top. The cities were
chosen among about 30 candidate centres for the completeness of the height data.

## Use

```bash
uavwindsim cities                                  # list the tiles
uavwindsim run examples/cities/warsaw.json -o results/warsaw
uavwindsim city-scenario london --wind-from SW --wind-speed 8 -o london_sw8.json
```

```python
from uavwindsim import Scenario, run_scenario
from uavwindsim.cities import load_city, city_metadata

vmap = load_city("new_york")            # VoxelMap, 1000 x 1000 x 120
meta = city_metadata("new_york")        # source, licence, statistics, start_m, goal_m
run = run_scenario(Scenario.from_json("examples/cities/new_york.json"), "results/ny")
```

In a scenario file the environment is `{"city": "<key>"}`.

## How a tile is built

`uavwindsim build-city <key>` (or `uavwindsim.cities.build_city`) rebuilds a bundled tile;
`uavwindsim build-city <new key> --lat .. --lon ..` builds a tile anywhere Overture has
buildings. It needs the extra dependencies `pip install "uavwindsim[cities]"` (pyarrow,
shapely, pyproj) and network access to the public Overture bucket on AWS S3 (anonymous
access, no account). A tile takes about 10–15 s after a one-off index of the release
(about 10 s, cached in `~/.cache/uavwindsim/overture`).

1. **Fetch.** Only the Parquet row groups of `theme=buildings/type=building` and
   `type=building_part` whose bounding box meets the tile are read.
2. **Local frame.** Transverse Mercator centred on the tile, x east, y north, z up, origin at
   the south-west corner; terrain is flat (heights are above ground).
3. **LoD1 prisms.** A building with parts is replaced by its parts (OpenStreetMap Simple 3D
   Buildings rule). Top: `height`, else `num_floors` × 3 m, else the median height of the 10
   nearest buildings with a known height. Base: `min_height`, else `min_floor` × 3 m, else 0.
   Underground buildings are dropped. The share of each height source is in the metadata.
4. **Voxels.** A voxel is occupied when the footprint interior overlaps its cell and its
   height range overlaps the prism; a voxel is in the 5 m clearance zone when its closed cube
   lies within 5 m of a building.
5. **Endpoints.** Start and goal are the points at 5 m altitude nearest to (20, 20, 5) and
   (980, 980, 5) that lie in the largest connected region of air at least 3 m from the
   clearance zone, so a route between them exists.

Each tile has a `<key>.json` with the source release, licence and attribution, the PROJ
string of the local frame, the height-source shares, occupied and prohibited fractions and
the endpoints.

## Example paths and test flights

For the cities, `uavwindsim.planning.plan_example_path` gives a collision-free cubic B-spline: weighted A*
on a 2 m grid that keeps 2 m from the clearance zone (climbing costs 3× level flight), greedy
shortcuts, and corners rounded by three control points each, with the rounding reduced until
the whole spline keeps 1 m from the clearance zone. These paths are examples for flying the
maps, **not optimised paths**; replace the control points with those of your own planner.

`examples/cities/<key>.json` holds these paths with a 5 m/s westerly wind
(`tools/make_city_examples.py` regenerates them and writes `examples/cities/results.csv`).
Results with the default vehicle and controller (MTSOS mesh step 0.5 m):

| City | Start [m] | Goal [m] | Control points | Path length | T_ref | Arrival | Max / RMS tracking error | Min. clearance | Peak tilt |
|---|---|---|---|---|---|---|---|---|---|
| Warsaw | (19.5, 19.5, 5) | (979.5, 979.5, 5) | 53 | 1414 m | 87.0 s | 87.0 s | 0.24 / 0.10 m | 8.1 m | 42.4° |
| London | (18.5, 19.5, 5) | (962.5, 942.5, 5) | 38 | 1384 m | 84.2 s | 84.2 s | 0.25 / 0.08 m | 8.0 m | 43.7° |
| Vienna | (19.5, 19.5, 5) | (978.5, 978.5, 5) | 26 | 1384 m | 75.3 s | 75.4 s | 0.42 / 0.08 m | 7.6 m | 44.9° |
| New York | (10.5, 28.5, 5) | (966.5, 989.5, 5) | 62 | 1607 m | 133.5 s | 133.5 s | 0.26 / 0.09 m | 8.2 m | 41.8° |
| Chicago | (19.5, 19.5, 5) | (965.5, 979.5, 5) | 83 | 1777 m | 143.5 s | 143.5 s | 0.26 / 0.10 m | 8.0 m | 39.2° |
| São Paulo | (6.5, 3.5, 5) | (979.5, 979.5, 5) | 29 | 1440 m | 92.0 s | 92.0 s | 0.26 / 0.06 m | 7.7 m | 40.0° |
| Singapore | (12.5, 12.5, 5) | (979.5, 979.5, 5) | 59 | 1508 m | 95.7 s | 95.7 s | 0.28 / 0.09 m | 8.0 m | 42.1° |
| Osaka | (23.5, 26.5, 5) | (951.5, 996.5, 5) | 68 | 1480 m | 108.7 s | 108.7 s | 0.30 / 0.10 m | 8.0 m | 42.4° |

All eight references were accepted by MTSOS (geometry certified against the clearance zone),
all flights arrived, none entered the clearance zone, and the peak airspeed stayed within
1.8 % of the 20 m/s limit.

## Limitations of the city data

- LoD1 only: flat roofs, no spires, antennas, overhangs or bridges unless mapped as parts.
- Flat terrain; heights are above local ground.
- Heights are partly estimated (London: 24 % of the footprint area), and OpenStreetMap
  heights are volunteered data of varying accuracy.
- Trees, cranes, power lines and temporary structures are not included.

## Licence

The city maps are derived from OpenStreetMap and other sources through Overture Maps and are
licensed under the **Open Database License 1.0**, separately from the MIT-licensed code. Any
figure or result made from them must carry "© OpenStreetMap contributors, Overture Maps
Foundation". Details: [src/uavwindsim/data/cities/LICENSE-DATA.md](../src/uavwindsim/data/cities/LICENSE-DATA.md).
