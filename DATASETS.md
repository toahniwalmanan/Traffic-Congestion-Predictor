# Free Datasets for This Project

Every option below is free. A better dataset can fix two problems that no amount of modelling
fixes in the current one:

1. **Hourly sampling.** With 60-minute intervals the model predicts *one hour ahead*, which is too
   coarse for the "real-time navigation" framing in the README.
2. **`vehicle_count` is a proxy, not congestion.** Congestion is about **speed and flow**, not how
   many vehicles a camera can see. A count of 6 means something different on an 8-lane expressway
   than at a side junction, yet the current label applies one threshold to all 90 cameras.

Datasets that record **speed** at **sub-15-minute** resolution fix both at once.

---

## Recommendation

| Goal | Dataset |
|---|---|
| **Best overall upgrade** | **METR-LA** or **PEMS-BAY**: speed-based, 5-minute, standard benchmark |
| Keep the Singapore narrative | **LTA DataMall** Traffic Speed Bands |
| Add weather and holiday features cheaply | **Metro Interstate Traffic Volume** |
| Scale to a research-grade project | **PeMS** (raw) or **LargeST** (preprocessed) |
| Multi-city generalisation | **UTD19** |

---

## Tier 1: Best fit

### METR-LA / PEMS-BAY ⭐ recommended

The standard academic benchmarks for traffic forecasting.

- **METR-LA**: 207 loop detectors in Los Angeles, Mar–Jun 2012, **5-minute** intervals, **speed**
- **PEMS-BAY**: 325 detectors in the Bay Area, Jan–May 2017, **5-minute** intervals, **speed**

**Why it fixes your problems:** speed *is* congestion, so the label stops being a proxy and the
threshold becomes defensible (for example, a ratio to free-flow speed). 5-minute sampling makes
"short-term prediction" genuinely short-term. Both ship with sensor adjacency graphs, so the project
can grow into spatial modelling later.

**Bonus for a report:** published baselines exist, so you can compare your numbers with the
literature as well as with persistence.

- Download: <https://github.com/liyaguang/DCRNN> (canonical source, with direct download links)

### LTA DataMall (Singapore) ⭐ if keeping the current narrative

Your current data is Singapore camera imagery from data.gov.sg. LTA DataMall is the same city's
official transport API, so it's the natural continuation.

- **Traffic Speed Bands**: current speeds on expressways and arterial roads, expressed as bands
- **Traffic Incidents**: accidents, breakdowns, road blocks and diversions
- Free API key after developer registration

**Why it's strong:** speed bands are real congestion ground truth, and the incidents feed is a
signal your model currently has no access to. Incidents are exactly what makes traffic deviate from
its weekly pattern, and that is where a model can beat persistence.

**Caveat:** the speed-band and incident endpoints return *current* conditions. To build training
history you would need to poll them and store snapshots yourself (for example with a cron job), or
use them to enrich the existing 2023 camera data. Check DataMall's static datasets for historical
extracts before committing to this, and plan for collection time.

- Dynamic datasets: <https://datamall.lta.gov.sg/content/datamall/en/dynamic-data.html>
- Overview and registration: <https://www.developer.tech.gov.sg/products/categories/data-and-apis/land-transport-datamall/overview>

---

## Tier 2: Easy wins

### Metro Interstate Traffic Volume ⭐ best for weather and holiday features

Hourly westbound I-94 traffic volume between Minneapolis and St Paul, **2012–2018**, with **hourly
weather features and holiday flags** included.

**Why it's useful:** it's hourly, exactly like your current data, so your feature pipeline transfers
almost unchanged, and it adds the external signals you're missing. Weather and holidays explain
deviations from the weekly pattern that persistence cannot anticipate, which makes them the classic
way to beat a persistence baseline.

It's small and single-series, so iteration is fast.

- UCI: <https://archive.ics.uci.edu/ml/datasets/Metro+Interstate+Traffic+Volume>
- Kaggle mirror: <https://www.kaggle.com/datasets/anshtanwar/metro-interstate-traffic-volume>

### Kaggle Traffic Prediction Dataset (fedesoriano)

Hourly vehicle counts at four junctions. Small and clean: good for fast prototyping and for checking
a pipeline before running it on something large.

- <https://www.kaggle.com/datasets/fedesoriano/traffic-prediction-dataset>

---

## Tier 3: Research scale

### Caltrans PeMS

The raw source behind METR-LA, PEMS-BAY and LargeST: about 40,000 detectors across California,
30-second samples aggregated to 5 minutes, and more than ten years of history.

Registration is free but needs approval, typically within one or two business days. Use this if you
need a region or time window the prepackaged benchmarks don't cover; otherwise the benchmarks are
less work.

- Portal: <https://pems.dot.ca.gov/>
- Background: <https://dot.ca.gov/programs/traffic-operations/mpr/pems-source>

### LargeST

A benchmark built from PeMS: **8,600** mainline detectors, **2017–2021**, 5-minute data aggregated
to 15-minute windows. It gives you PeMS scale without scraping PeMS.

- Paper and data links: <https://arxiv.org/pdf/2306.08259>

### UTD19 (multi-city)

**23,541 detectors across 40 cities** (London, Tokyo, Zurich and others), with flow and occupancy at
3–5 minute intervals and about 3.8 years of data combined. It's the largest publicly available
multi-city traffic dataset, with free signup.

Best if you want to show that the model **generalises across cities**: a strong result for a project
report, and a more interesting claim than single-city accuracy.

- <https://utd19.ethz.ch/>

---

## Migration note

Whichever you choose, the pipeline changes are small, but three things must change with it:

1. **Derive the label from speed, not counts.** With speed data the natural definition is a ratio to
   free-flow speed (for example >80% free flow, 50–80% moderate, <50% congested). That is per-sensor
   by construction and removes the arbitrary global threshold.
2. **Build seasonal lags with a time-based lookup, not row shifts.** Look up `timestamp - 24h` and
   `timestamp - 7d` directly (see `IMPROVEMENTS.md` §1.2). In the current data, row shifts land more
   than 30 minutes off target for 29–87% of rows because of gaps, and finer sampling makes a shift
   count like `shift(2016)` even easier to get wrong.
3. **Recompute the persistence baseline.** It will be **higher** at 5-minute resolution than at
   hourly, because traffic changes little in five minutes, so expect a harder bar. That's not a
   failure: it's the right bar, and an honest comparison against it is worth more than a flattering
   number measured against nothing.
