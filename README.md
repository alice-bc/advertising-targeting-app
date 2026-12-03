# advertising-targeting-app
ML-based advertising targeting using propensity and uplift modeling

# Who Should See the Ad?

### Comparing Conversion Prediction and Uplift Modeling for Advertising Targeting

**Boston College | MESA8414: Applied AI & Machine Learning | Final Project**

[**Live Streamlit Application**](https://advertising-targeting-app.streamlit.app/)

## Project Overview

Traditional advertising models often focus on identifying customers who are most likely to convert. However, a customer with a high conversion probability might convert even without being targeted by an advertising campaign.

This project explores a different question:

**Can machine learning identify customers whose conversion probability increases because of advertising, rather than simply predicting who is most likely to convert?**

I compared traditional conversion prediction with uplift modeling to evaluate how different targeting strategies could support advertising decisions under limited budgets.

The project also includes an interactive Streamlit application that demonstrates how these models could be used in a business setting.

## Dataset

I used the [Criteo Uplift Prediction Dataset v2.1](https://huggingface.co/datasets/criteo/criteo-uplift), which contains approximately 13.98 million observations from an advertising experiment.

The dataset includes:

- 12 anonymized numerical features (`f0`–`f11`)
- `treatment`: Campaign assignment
- `exposure`: Actual advertisement exposure
- `visit`: Website visit outcome
- `conversion`: Conversion outcome

For computational efficiency, I randomly sampled 1,000,000 observations for machine learning and used a separate sample of 200,000 observations for initial exploratory analysis.

The modeling sample was divided into 80% training and 20% testing, with a separate validation split during model development.

## Machine Learning Approach

I implemented three modeling approaches:

**1. Conversion Propensity Model**

A Logistic Regression model that predicts the probability of conversion, regardless of treatment assignment.

**2. T-Learner**

Two separate Logistic Regression models estimate conversion probabilities under treatment and control. Predicted uplift is calculated as the difference between these probabilities.

**3. S-Learner**

A single Logistic Regression model uses treatment assignment and treatment-feature interactions to estimate conditional treatment effects.

I compared targeting strategies using Qini curves and Area Under the Uplift Curve (AUUC). I also performed bootstrap analysis to examine uncertainty in the model comparison.

## Key Results

### Final Test Performance

| Targeting Strategy | Test AUUC | Qini Coefficient |
|---|---:|---:|
| Random Targeting | 96.54 | 0.00 |
| Conversion Propensity | 177.47 | 80.93 |
| T-Learner Uplift | **182.22** | **85.68** |

Both machine learning strategies performed better than the random targeting reference in the observed test results.

The T-Learner achieved a slightly higher AUUC than traditional conversion propensity targeting. However, the difference was relatively small, and the evaluation did not establish a statistically significant advantage.

### Advertising Budget Analysis

The models were also evaluated at different targeting coverage levels.

At 50% coverage, the estimated incremental conversions were:

| Strategy | Estimated Incremental Conversions |
|---|---:|
| Random Targeting | 113.54 |
| Propensity Targeting | 222.91 |
| Uplift Targeting | **231.17** |

These estimates suggest that selecting higher-ranked customers could be more effective than random targeting under limited advertising budgets.

### Cost-Benefit Analysis

I evaluated hypothetical scenarios using a value of $50 per incremental conversion and targeting costs of $0.01, $0.05, and $0.10 per user.

The preferred targeting strategy changed depending on the assumed cost:

- At $0.01 per targeted user, uplift targeting at 50% coverage produced the highest estimated net value among the evaluated scenarios.
- At $0.05 and $0.10 per targeted user, propensity targeting at 10% coverage produced the highest estimated net value.

These results highlight the importance of considering advertising costs alongside model performance.

All financial results are illustrative and do not represent actual campaign profits.

## Streamlit Application

**Live App:** https://advertising-targeting-app.streamlit.app/

I developed an interactive application to demonstrate how the models could support advertising targeting decisions.

The application allows users to:

- Upload a CSV file containing the 12 anonymized features.
- Generate conversion propensity and predicted uplift scores.
- Compare propensity-based and uplift-based targeting.
- Choose the percentage of customers to target.
- Adjust hypothetical conversion values and targeting costs.
- Estimate incremental conversions and net value.
- Download customer-level targeting results.

### How to Use

1. Open the Streamlit application.
2. Upload a CSV file containing columns `f0` through `f11`.
3. Review the prediction results.
4. Select either Propensity Targeting or Uplift Targeting.
5. Adjust the targeting coverage and financial assumptions.
6. Review the estimated results and download the CSV output.

The application supports up to 50,000 observations per uploaded file.

## Running the Application Locally

Clone the repository and install the required dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

The application requires the following files in the same directory:

```text
advertising-targeting-app/
├── app.py
├── advertising_models.joblib
├── requirements.txt
└── README.md
```

The saved models were trained using scikit-learn 1.6.1.

## Limitations and Future Work

This project has several limitations:

- **Treatment vs. exposure:** Uplift estimates reflect campaign assignment rather than the causal effect of actual advertisement exposure.
- **Rare conversions:** The conversion rate was approximately 0.3%, making treatment effect estimation challenging.
- **Model complexity:** The uplift models were based on Logistic Regression and may not capture complex nonlinear relationships.
- **Evaluation uncertainty:** The difference between propensity and uplift targeting was relatively small.
- **Hypothetical financial assumptions:** Actual advertising costs and conversion values were not available.

Future work could include nonlinear uplift models, additional experimental validation, and evaluation using real advertising costs and revenue.

The application is an educational proof of concept and should not be treated as a production-ready advertising decision system.

## References

- [Criteo Uplift Prediction Dataset](https://ailab.criteo.com/criteo-uplift-prediction-dataset/)
- [Gutierrez & Gérardy (2017), Causal Inference and Uplift Modelling](https://proceedings.mlr.press/v67/gutierrez17a.html)
- [Künzel et al. (2019), Metalearners for Estimating Heterogeneous Treatment Effects](https://doi.org/10.1073/pnas.1804597116)
- [Diemert et al. (2021), A Large Scale Benchmark for Individual Treatment Effect Prediction and Uplift Modeling](https://arxiv.org/abs/2111.10106)

## Generative AI Disclosure

I used OpenAI's ChatGPT to assist with Python code development, debugging, model evaluation implementation, documentation, and Streamlit application development.

I executed and tested the code, examined the analytical results, and developed the project's conclusions based on the dataset and model outputs.
