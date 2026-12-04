# 🏦 LoanTap Credit Risk: Should We Extend the Loan?

> LoanTap needs to decide which personal-loan applicants to approve; this project builds a default-risk model, picks the approval line by **expected profit rather than accuracy**, and exposes a data trap that would have made a weaker model look 90% accurate.

### Project Demo



![Streamlit app demo](assets/demo.gif)

<details>
<summary>Key charts from the analysis notebook</summary>

![Analysis charts](assets/analysis_charts.gif)

</details>


## Technical Win

**1. Caught a data artifact that inflated accuracy from ~80% to ~90%.** The address field holds only 10 zip codes, and they separate loans impossibly cleanly: three are **100%** charged off (about 33K loans), three are **0%**, and four sit exactly at the 19.6% average. State, by contrast, barely matters (18% to 21%). Adding zip code to the model is what produced the case-study headline ("89% accuracy, 94% precision"). It is a property of how the dataset was built, and using location this way would also be a **fair-lending (redlining) risk**, so the final model excludes it.

| Model (same 70/30 split) | ROC AUC |
|---|---|
| Application features only (no grade / rate) | 0.689 |
| **+ LoanTap grade & interest rate (final)** | **0.712** |
| Gradient boosting, same features | 0.722 |
| Logistic regression + zip code (artifact) | 0.907 |
| Final model, trained on 2007–13 and tested on 2014–15 | 0.701 |

The honest model has **modest discrimination**. A gradient-boosted model barely beats it, so the signal in these columns is limited rather than the model being too simple. Predicted probabilities are well calibrated (predicted and observed rates agree within about one point across deciles).

**2. Chose the approval line by economics, not by accuracy or F1.** An approve-everyone policy has a 19.6% default rate, so accuracy and "precision vs recall" depend entirely on an arbitrary 0.5 cut-off. Instead the app uses the cost-sensitive rule *approve if P(default) < margin ÷ (margin + loss-given-default)*. On the holdout set (illustrative economics):

| Margin / loss on default | Approve everyone | Best grade-only rule | **Model threshold** | Model vs grade rule |
|---|---|---|---|---|
| 8% / 55% | -$87.9M | +$10.6M (A only) | **+$15.1M** | +42% |
| 10% / 55% | -$61.6M | +$23.1M (A–B) | **+$26.5M** | +15% |
| 12% / 50% | -$17.6M | +$39.3M (A–B) | **+$44.9M** | +14% |

At 8% / 55% the model approves 35% of applicants and their default rate is 8.2%, versus 19.6% overall.

**3. Imbalance wasn't the real problem.** Class-weighted training gives the same AUC (0.712 vs 0.712). The original notebook's SMOTE "improvement" from AUC 0.72 to 0.80 came from computing AUC on hard 0/1 predictions rather than probabilities; with probabilities nothing changed. What matters is where you set the threshold.

## Key Insights

- **Grade is the strongest signal and it is monotonic:** charge-off rises from 6.3% (A) to 47.8% (G).
- **Term matters a lot:** 60-month loans default at 31.9% vs 15.8% for 36-month loans.
- **Other risk drivers:** debt-to-income, revolving utilisation, number of open lines and loan size raise risk; higher income lowers it. Renters (22.7%) default more than mortgage holders (17.0%). Small-business loans are the riskiest purpose (29.5%).
- **Counter-intuitive:** "Not Verified" income defaults *less* (14.6%) than verified income (22.3%), probably because LoanTap verifies the riskier applicants. A reminder that correlation in lending data reflects past policy.
- **Default rates drift:** 15.7% for 2007–13 loans vs 24.0% for 2014–15, so the threshold should be re-checked as conditions change. (Loans from 2016 look better only because many hadn't had time to default.)


## How to Run

```bash
git clone https://github.com/your-username/loantap-credit-risk.git
cd loantap-credit-risk
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```


## Project Structure

```
├── app.py                 # Streamlit: underwriting, policy simulator, insights, data check
├── train.py               # trains model, writes model.json + holdout sample
├── features.py            # feature engineering
├── model/model.json       # exported logistic regression (no pickle)
├── data/holdout.csv.gz    # scored holdout loans for the simulator
├── data/zip_stats.csv     # the zip-code artifact
├── notebooks/             # original case-study notebook
└── assets/                # README GIFs
```

## Limitations

- The margin and loss-given-default values are **illustrative assumptions**; real figures need LoanTap's cost of funds, fees and recovery data.
- The data contains only loans that were already approved, so the model is only validated on that population (selection bias).
- Modest AUC (0.71) means this should support underwriters, not replace them; the app handles individual applicants only.
- Next steps: add recovery and repayment-timing data for true profit modelling, test calibration over time, and run a fairness review across protected groups.

## Tech Stack
Python · pandas · scikit-learn · Machine Learning · Classification Algorithms(Logistic Regression, Ensemble Models) · Streamlit

## License
MIT
