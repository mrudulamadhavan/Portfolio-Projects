# 🏃 Aerofit Treadmill Customer Profiling

> Aerofit sells three treadmills but doesn't know who buys which; this project profiles the buyer of each model, quantifies what actually separates them, and ships an app that matches a customer to the right treadmill.

### Project Demo

🔗 **Streamlit App Link :** https://aerometrics.streamlit.app/

![Streamlit app demo](assets/demo.gif)

<details>
<summary>Key charts from the analysis notebook</summary>

![Analysis charts](assets/analysis_charts.gif)

</details>

## Architecture

```mermaid
flowchart LR
    A[aerofit_treadmill.txt<br/>180 buyers, 9 cols] --> B[Cleaning + descriptive stats]
    B --> C[Univariate / bivariate EDA<br/>correlations]
    C --> D[Contingency tables<br/>marginal + conditional P]
    D --> E[Logistic regression<br/>5-fold CV]
    E --> F[Streamlit app<br/>matcher + profiles + tables]
```

## Technical Win

**Found where the signal is, and where it isn't.** Predicting which of three models a buyer chose, with 5-fold cross-validation:

| Approach | CV accuracy |
|---|---|
| Always guess KP281 (baseline) | 44% |
| Income only | 56% |
| Income + miles + fitness + usage | 66% |
| **Logistic regression, all features (used in app)** | **64%** |
| Depth-3 decision tree | 68% |

Fold-to-fold spread is about ±8 points, so the logistic regression and tree are not meaningfully different.

**Where the gain comes from:** the model identifies **39 of 40 KP781 buyers**, but only 16 of 60 KP481 buyers. KP781 is a distinct segment; KP281 and KP481 are not.

| | KP281 | KP481 | KP781 |
|---|---|---|---|
| Buyers | 80 (44%) | 60 (33%) | 40 (22%) |
| Share of revenue | 37% | 32% | 31% |
| Mean income | $46.4K | $49.0K | **$75.4K** |
| Mean planned miles / week | 83 | 88 | **167** |
| Mean uses / week | 3.1 | 3.1 | **4.8** |
| Mean self-rated fitness | 3.0 | 2.9 | **4.6** |
| Mean education (years) | 15.0 | 15.1 | **17.3** |

## Key Insights and Recommendations

- **KP781 is a high-income, high-commitment product.** Its buyers earn about $29K more and plan nearly twice the weekly mileage. It brings 31% of revenue from 22% of buyers.
- **Women are a gap, not a preference.** Only 7 of 40 KP781 buyers are women. P(KP781 | female) is 9% vs 32% for men, while KP281 and KP481 split roughly evenly. A KP781 campaign aimed at fit, higher-earning women is the clearest growth opportunity in this data.
- **KP281 and KP481 buyers look almost the same** on every measured variable (age, income, usage, fitness, miles). If the models are meant to serve different customers, the current marketing isn't reaching them differently; consider clearer positioning or a feature/price review.
- **Marital status doesn't predict the model.** P(KP781 | partnered) is 21.5% vs 23.3% for single buyers. Partnered customers simply make up 59% of the sample.
- **Planned usage, fitness and miles move together** (miles vs fitness r = 0.79, miles vs usage r = 0.76), and income tracks education (r = 0.63).



## How to Run

```bash
git clone https://github.com/your-username/aerofit-treadmill-profiling.git
cd aerofit-treadmill-profiling
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```


## Project Structure

```
├── app.py                  # Streamlit app: matcher, profiles, probability tables
├── data/aerofit_treadmill.txt
├── notebooks/              # EDA, contingency tables, insights
├── assets/                 # README GIFs
└── requirements.txt
```

## Limitations

- The data only covers people who **already bought**, so the matcher predicts which model a buyer chose, not whether someone will buy.
- 180 rows is small, and usage, fitness and miles are self-reported plans, not measured behaviour.
- Next steps: add price sensitivity or purchase-channel data, and test the KP781-for-women hypothesis with a campaign.

## Tech Stack
Python · pandas · scikit-learn · Altair · Streamlit

## License
MIT
