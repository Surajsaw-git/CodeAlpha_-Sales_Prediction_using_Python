# Interview Notes — Sales Prediction using Machine Learning
## 50 Questions & Answers

---

## Section 1: Problem Definition & Data Processing (Q1-Q15)

**Q1. What is the business problem this project aims to solve?**
> A: The project aims to optimize marketing campaign expenditures. By forecasting product sales based on advertising spends across TV, Radio, and Newspaper channels, brand managers can allocate budgets to maximize ROI and sales.

**Q2. What features does the dataset contain?**
> A: It contains TV advertising budget, Radio advertising budget, and Newspaper advertising budget as independent variables (in thousands of dollars), and product Sales as the dependent target variable (in thousands of units).

**Q3. How did you download and validate the dataset?**
> A: We programmed `load_data.py` to fetch the Advertising CSV from a public mirror URL, rename columns to standard casings, verify the presence of TV, Radio, Newspaper, and Sales columns, drop duplicate rows, and save raw and cleaned CSVs.

**Q4. What fallbacks were implemented in case the download fails?**
> A: The script checks a secondary fallback URL, and if that also fails, it programmatically generates a realistic synthetic dataset using random normal noise and non-linear interactions to ensure the pipeline runs.

**Q5. Why did you drop the index column Unnamed: 0?**
> A: Because it was just a row counter representing original CSV index offsets, carrying no information for machine learning modeling.

**Q6. What duplicate rows were present and how did you handle them?**
> A: The original Advertising dataset has 0 duplicate rows, but we built a robust `.drop_duplicates()` filter to ensure future dataset versions do not suffer from leakage.

**Q7. How did you check for missing values?**
> A: We audited the dataset using `.isnull().sum()`. No missing values were found, confirming the dataset is 100% complete.

**Q8. What outlier detection strategy did you use?**
> A: We used the IQR (Interquartile Range) method, looking at boxplots of TV, Radio, Newspaper, and Sales. No extreme anomalies were found, so no data clipping was necessary.

**Q9. What feature engineering did you perform?**
> A: We derived a new feature `Total_Budget` (TV + Radio + Newspaper) and budget mix ratios: `TV_Budget_Ratio`, `Radio_Budget_Ratio`, and `Newspaper_Budget_Ratio`.

**Q10. Why are budget ratios useful for predicting sales?**
> A: Because they represent the budget mix (allocation balance) rather than just absolute spending volumes, helping the model capture the relative ROI efficiency of channels.

**Q11. How did you handle division-by-zero checks when computing ratios?**
> A: We added a small epsilon value ($1\times10^{-5}$) to the denominator (`Total_Budget`) to prevent division-by-zero runtime errors in cases where total spend is 0.

**Q12. What scaling did you apply to features and why?**
> A: We applied standard scaling (StandardScaler) to give features a mean of 0 and variance of 1. This is critical for SVR and linear models to converge stably.

**Q13. Why is standard scaling not strictly necessary for tree models like XGBoost?**
> A: Because tree-based split decisions are scale-invariant: splits are based on order thresholds, not distance calculations. However, we keep it in the pipeline to compare SVR and linear models fairly.

**Q14. How did you partition the dataset?**
> A: We split it into 80% training (160 rows) and 20% testing (40 rows) partitions, using a fixed random seed (42) for reproducibility.

**Q15. What are the key target correlations in this dataset?**
> A: TV has the highest positive correlation with Sales (+0.78), followed by Radio (+0.58), and Newspaper (+0.23).

---

## Section 2: Model Training & Evaluation (Q16-Q35)

**Q16. What 8 models did you train and compare?**
> A: Linear Regression, Ridge, Lasso, Decision Tree, Random Forest, Gradient Boosting, XGBoost, and SVR.

**Q17. Which model performed the best and what were its scores?**
> A: XGBoost Regressor performed best, achieving an $R^2$ score of **96.57%** and a Mean Absolute Error (MAE) of **0.81 units** on the test split.

**Q18. What hyperparameters were tuned on the XGBoost model?**
> A: We tuned `max_depth` (depth of trees) and `n_estimators` (number of boosting rounds) using GridSearchCV.

**Q19. What parameters were selected by GridSearchCV?**
> A: The grid search selected `max_depth: 4` and `n_estimators: 50` for the XGBoost model.

**Q20. What cross-validation did you perform?**
> A: We performed 5-fold cross-validation on the train set, achieving an average $R^2$ of **95.63% ± 1.39%**.

**Q21. Why is 5-fold cross-validation preferred over a single train-test validation?**
> A: It splits the dataset into 5 unique partitions and runs 5 separate fits, verifying that model accuracy is consistent and not biased by a lucky train/test split.

**Q22. What metrics did you use to compare the models?**
> A: MAE, MSE, RMSE, MAPE, Median Absolute Error, Explained Variance, $R^2$, and Adjusted $R^2$.

**Q23. What is the difference between $R^2$ and Explained Variance?**
> A: $R^2$ measures how well the model predicts variance, penalizing systematic bias. Explained Variance ignores systematic bias, focusing only on relative variance mapping.

**Q24. What is Adjusted $R^2$ and why did you track it?**
> A: Adjusted $R^2$ penalizes adding extra features that carry no predictive information, preventing overfitting: $1 - (1-R^2)(n-1)/(n-p-1)$.

**Q25. What is MAPE?**
> A: Mean Absolute Percentage Error. It measures error as a percentage of actual sales values, making it highly intuitive for business stakeholders.

**Q26. What does a residual plot verify?**
> A: It verifies homoscedasticity (uniform error variance). If errors are randomly scattered around the 0 line, the model's error assumptions are validated.

**Q27. What is Lasso Regression and what did it reveal?**
> A: Lasso adds an L1 penalty to loss, shrinking coefficients of non-important features to exactly 0. It shrieked Newspaper spend coefficients, confirming it has low utility.

**Q28. What is Ridge Regression?**
> A: Ridge adds an L2 penalty to loss, shrinking coefficients toward 0 but never setting them to exactly 0, which helps handle multicollinearity.

**Q29. Why did tree-based ensembles perform better than Linear Regression?**
> A: Because tree models can capture the non-linear interaction effect between TV and Radio campaigns without requiring manual polynomial features.

**Q30. What is a learning curve?**
> A: It plots train vs validation scores against training size. It helps diagnose whether the model suffers from high bias (underfitting) or high variance (overfitting).

**Q31. How did you save the trained model artifacts?**
> A: We serialized them using `joblib.dump()` into `models/best_model.pkl` and `models/preprocessing_pipeline.pkl`.

**Q32. How do you prevent target leakage during scaling?**
> A: By fitting the scaler on the training partition only, and then applying `transform()` on both training and test partitions.

**Q33. What is the disadvantage of a single Decision Tree?**
> A: It is highly prone to overfitting, resulting in high variance. Ensembles like Random Forest or XGBoost resolve this by averaging many trees.

**Q34. What is Gradient Boosting?**
> A: It builds trees sequentially, where each new tree is fit on the residuals (errors) of the previous trees, minimizing loss using gradient descent.

**Q35. Why did SVR perform worse than tree ensembles?**
> A: Support Vector Regression struggles with categorical relationships or ratio changes unless kernel parameters are extensively tuned.

---

## Section 3: Explainability, ROI, & Deployments (Q36-Q50)

**Q36. What is SHAP?**
> A: SHAP (SHapley Additive exPlanations) is a game-theoretic approach that explains individual predictions by calculating the contribution of each feature to the final prediction.

**Q37. What did the SHAP summary plot show?**
> A: It ranked TV and Total_Budget as the strongest positive contributors, while Newspaper had close to zero SHAP contribution.

**Q38. What is the SHAP dependence plot?**
> A: It plots a feature value (e.g. TV spend) against its SHAP value, showing the marginal relationship between budget size and price impact.

**Q39. What is Permutation Feature Importance?**
> A: It measures feature importance by randomly shuffling a single feature column in the test set and observing the resulting drop in model accuracy ($R^2$).

**Q40. How did SHAP importance compare with Permutation Importance?**
> A: Both ranked TV as the primary driver, followed by Total_Budget and Radio. Newspaper spend ranked last in both methods.

**Q41. What is the What-if Scenario tool?**
> A: A CLI and API tool in `predict.py` that compares baseline predicted sales against a modified budget configuration (e.g. +20% TV, -10% Radio) and prints absolute and percentage changes.

**Q42. How does the ROI Calculator work in the dashboard?**
> A: It takes ad spend budgets and a product retail price, predicts unit sales, calculates total revenue, and outputs Net Profit and Campaign ROI percentage.

**Q43. What is the recommended budget allocation mix?**
> A: TV should receive 70-75% of spend, Radio 20-25%, and Newspaper spend should be minimized to 0-5%.

**Q44. What is the projected sales increase from reallocating print spend?**
> A: Shifting Newspaper spend entirely to TV and Radio is projected to increase product sales by +8% to +12% without increasing absolute marketing budget.

**Q45. What endpoints does api.py expose?**
> A: `GET /` (health check), `POST /predict` (single), `POST /predict_whatif` (scenario), and `POST /predict_batch` (batch).

**Q46. How did you validate API payloads?**
> A: Using Pydantic schemas with constraints (e.g. spend values must be greater than or equal to 0).

**Q47. What does the Dockerfile do?**
> A: It packages the FastAPI microservice inside a lightweight Python container, installs requirements, and runs Uvicorn.

**Q48. What does docker-compose.yml orchestrate?**
> A: It builds and launches both the FastAPI endpoint container (port 8000) and the Streamlit dashboard container (port 8501) together.

**Q49. What is data drift in marketing context?**
> A: A shift in platform efficiency (e.g. print ads become less effective or TV audience decreases), causing the trained model weights to become obsolete.

**Q50. How would you handle model drift?**
> A: Set up automated pipelines to retrain the model monthly using fresh sales data fronted by data drift checks (like KS tests).
