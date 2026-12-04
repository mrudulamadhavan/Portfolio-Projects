# 🎓 Jamboree Graduate Admission Predictor

> Applicants can't tell how their scores translate into admission odds; this linear regression model estimates **Chance of Admit** from GRE, TOEFL, CGPA and profile strength, and shows which factors matter most.

### Project Demo

🔗 **Streamlit App Link:** https://jamboree-admit-predictor.streamlit.app/

![Streamlit app demo](assets/demo.gif)

<details>
<summary>Key charts from the analysis notebook</summary>

![Analysis charts](assets/analysis_charts.gif)

</details>


## Technical Win

I benchmarked the final model against simpler baselines on the same split (`random_state=42`) to see what each addition actually buys.

| Model | Test R² | MAE |
|---|---|---|
| CGPA only | 0.806 | 0.0446 |
| GRE + TOEFL + CGPA | 0.794 | 0.0460 |
| **All features except SOP (final)** | **0.819** | **0.0427** |

**Takeaway:** CGPA alone explains most of the variance; the remaining features add about 1.3 points of R². The model is most valuable for explaining *which factors matter*, not for squeezing out accuracy.

**Statistical checks on the final model**

| Check | Result |
|---|---|
| RMSE / MAPE | 0.061 / ~6.9% |
| Multicollinearity | All VIF < 5 |
| Feature selection | SOP dropped (p > 0.05), R² unchanged |
| Homoscedasticity | Goldfeld-Quandt p > 0.05 |
| Residuals | Mean ≈ 0, approximately normal (QQ plot) |

Linear and Ridge (R² 0.819) edged out Lasso with alpha = 0.01 (0.814).

## Key Insights

- CGPA is the strongest predictor, followed by GRE, TOEFL and LOR. GRE, TOEFL and CGPA are strongly correlated with each other.
- Research experience adds more than university rating or SOP. About 56% of applicants have research experience.
- Higher university rating and LOR strength are associated with higher admission chances.

## How to Run

```bash
    git clone https://github.com/your-username/jamboree-admission-predictor.git
    cd jamboree-admission-predictor
    python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
    pip install -r requirements.txt
    streamlit run app.py
```

## Project Structure

```
├── app.py                  # Streamlit predictor
├── data/Jamboree_Admission.csv
├── notebooks/              # EDA, modelling, assumption checks
├── assets/                 # README GIFs
└── requirements.txt
```

## Limitations

- 500 applicants is a small dataset, and the model is linear: for exceptional profiles it can predict above 100%, so the app caps results and warns.
- Predictions are statistical estimates, not guarantees. Real admissions depend on the specific university and program, which aren't in the data.
- Next steps: more data for low and mid score ranges, plus richer features (publications, certifications).

## Tech Stack
Python · pandas · scikit-learn · statsmodels · Streamlit

