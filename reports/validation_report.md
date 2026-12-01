# Processed data validation report

- Collisions: 503,475 rows
- Vehicles: 920,692 rows
- Casualties: 640,522 rows
- Checks passed: 19 of 19

| Check | Result | Rows failing | Note |
|---|---|---|---|
| Collisions: collision_index is unique and never missing | Pass | 0 |  |
| Vehicles: (collision_index, vehicle_reference) is unique | Pass | 0 |  |
| Casualties: (collision_index, vehicle_reference, casualty_reference) is unique | Pass | 0 |  |
| Every vehicle belongs to a known collision | Pass | 0 |  |
| Every casualty belongs to a known collision | Pass | 0 |  |
| number_of_vehicles matches the vehicle rows for each collision | Pass | 0 |  |
| number_of_casualties matches the casualty rows for each collision | Pass | 0 |  |
| Collision severity equals its most severe casualty | Pass | 0 |  |
| Collision severity is 1, 2 or 3 | Pass | 0 |  |
| Casualty severity is 1, 2 or 3 | Pass | 0 |  |
| Speed limit is a legal UK limit or missing | Pass | 0 |  |
| Coordinates fall inside the UK bounding box or are missing | Pass | 0 | 65 collisions have no coordinates |
| Police force is never missing | Pass | 0 |  |
| Every collision has a valid date | Pass | 0 |  |
| The year in the date matches collision_year | Pass | 0 |  |
| Years are consecutive with no gaps | Pass | 0 | years present: 2020, 2021, 2022, 2023, 2024 |
| Collisions: no -1 missing-value codes left in integer columns | Pass | 0 |  |
| Vehicles: no -1 missing-value codes left in integer columns | Pass | 0 |  |
| Casualties: no -1 missing-value codes left in integer columns | Pass | 0 |  |
