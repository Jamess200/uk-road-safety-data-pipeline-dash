# Exploratory analysis summary

Source: DfT road safety data, 2020 to 2024. All figures are calculated by `scripts/eda.py`.

## Headline numbers

- Collisions: 503,475 (fatal 7,491, serious 109,977, slight 386,007)
- Casualties: 640,522
- Share of collisions that are fatal or serious: 23.3%
- Busiest hour of the week: Friday at 15:00

## Collisions per year

| Year | Fatal | Serious | Slight | Total |
|---|---|---|---|---|
| 2020 | 1,391 | 18,355 | 71,453 | 91,199 |
| 2021 | 1,474 | 21,284 | 78,329 | 101,087 |
| 2022 | 1,602 | 23,333 | 81,069 | 106,004 |
| 2023 | 1,522 | 23,438 | 79,298 | 104,258 |
| 2024 | 1,502 | 23,567 | 75,858 | 100,927 |

## Fatal or serious share by speed limit

| Speed limit | Collisions | Fatal or serious | Share |
|---|---|---|---|
| 60 mph | 61,402 | 20,732 | 33.8% |
| 50 mph | 21,836 | 5,998 | 27.5% |
| 40 mph | 43,731 | 10,930 | 25.0% |
| 70 mph | 27,345 | 6,677 | 24.4% |
| 30 mph | 269,912 | 58,534 | 21.7% |
| 20 mph | 79,234 | 14,593 | 18.4% |

## Fatal or serious share by area

| Area | Collisions | Fatal or serious | Share |
|---|---|---|---|
| Rural | 163,504 | 47,038 | 28.8% |
| Urban | 339,903 | 70,412 | 20.7% |

## Fatal or serious share by light conditions

| Light | Collisions | Fatal or serious | Share |
|---|---|---|---|
| Darkness - no lighting | 26,591 | 9,104 | 34.2% |
| Darkness - lights unlit | 3,671 | 1,042 | 28.4% |
| Darkness - lights lit | 104,155 | 25,269 | 24.3% |
| Daylight | 359,837 | 80,405 | 22.3% |
| Darkness - lighting unknown | 9,202 | 1,641 | 17.8% |

## Killed or seriously injured share by road user

| Road user | Casualties | Fatal or serious | Share |
|---|---|---|---|
| Motorcyclist | 79,323 | 26,115 | 32.9% |
| Pedestrian | 89,170 | 27,148 | 30.4% |
| Other or unknown | 9,241 | 2,737 | 29.6% |
| Pedal cyclist | 77,993 | 19,169 | 24.6% |
| Van or goods vehicle occupant | 22,456 | 3,516 | 15.7% |
| Car occupant | 351,440 | 49,242 | 14.0% |
| Bus or minibus occupant | 10,899 | 1,383 | 12.7% |
