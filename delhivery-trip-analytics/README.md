# 🚚 Delhivery Trip Analytics

> Delhivery's raw checkpoint logs are too granular and messy to forecast from; this project turns them into clean trip-level data and an interactive dashboard showing busiest corridors, hourly demand, and how far routing estimates (OSRM) are from reality.

### Project Demo

🔗 **Streamlit App Link :** https://delhivery-trip-analytics.streamlit.app/


![Dashboard demo](assets/demo.gif)

<details>
<summary>Key charts from the analysis notebook</summary>

![Analysis charts](assets/analysis_charts.gif)

</details>

## Technical Win

**Compressed 144,867 checkpoint rows into 14,787 trips (about 10×)** with a two-stage aggregation (trip + source + destination, then trip), and engineered location and time features so the data is ready for forecasting.

| Stage | Rows |
|---|---|
| Raw checkpoints | 144,867 |
| After dropping rows with missing names | 144,316 |
| Segment level (trip + source + destination) | 26,222 |
| **Trip level** | **14,787** |

Beyond the original notebook, the reproducible pipeline (`prepare_data.py`) also **merges city aliases** (`Bangalore`, `Blr` → `Bengaluru`; `Maa` → `Chennai`; `Ccu` → `Kolkata`, and others) that otherwise split the same city across several labels, and reports duration in the correct unit (minutes).

## Key Findings

*(Data covers 29 states over 22 days, 12 Sep to 3 Oct 2018.)*

- **OSRM is consistently optimistic.** Actual time exceeded the OSRM estimate on 99% of trips, by a median of 80 minutes (median 2.1× the estimate). A forecast built directly on OSRM time would run far too fast. The gap likely includes loading, handovers and hub waiting, which the data can't separate.
- **Traffic is overwhelmingly local.** 82% of trips start and end in the same state; 46% stay within one city. The busiest corridors are Maharashtra (2,453 trips), Karnataka (2,057), Tamil Nadu (1,021) and Haryana (945); at city level, Bengaluru → Bengaluru leads with 1,662.
- **Demand is nocturnal.** Trips peak at 22:00 (1,123) and bottom out at 10:00 (262); 45% of trips are created between 20:00 and 02:59.
- **Two different businesses.** Carting is 60% of trips (median 80 min, 28 km); FTL is 40% (median 420 min, 189 km).
- **Weekday pattern:** Wednesday is busiest (2,731 trips) and Sunday quietest (1,753), though three weeks of data makes this indicative only.

## How to Run

```bash
git clone https://github.com/your-username/delhivery-trip-analytics.git
cd delhivery-trip-analytics
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The repo ships the processed `data/trips.csv` (2 MB). To rebuild it from the raw file, put `delhivery_data.csv` in `data/raw/` and run:

```bash
python prepare_data.py
```


## Project Structure

```
├── app.py                  # Streamlit dashboard (3 views + filters)
├── prepare_data.py         # raw checkpoints -> data/trips.csv
├── data/trips.csv          # processed trip-level data
├── notebooks/              # EDA, feature engineering, hypothesis tests
├── assets/                 # README GIFs
└── requirements.txt
```

## Limitations

- Only 22 days of data: no seasonality can be inferred, and the weekday and month patterns are indicative.
- Several source columns (`cutoff_factor`, `is_cutoff`, `factor`, and others) are undocumented and were excluded.
- `actual_time` and `osrm_time` are summed across segments, so very long multi-leg trips weigh heavily in time totals.
- Next step: build the forecasting model this dataset was prepared for (e.g. predicting delivery time from distance, route type and hour).

## Tech Stack
Python libraries(Pandas, NumPy, Scipy) · Streamlit 


