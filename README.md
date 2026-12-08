# Hamilton County Demographic Displacement Early-Warning System

## [View full interactive report](https://sokar5555.github.io/hamilton-displacement-warning/)

I’ve lived in Cincinnati my whole life, and I've seen gentrification happen in many parts of my city in real time over the years. Especially downtown. I built this project to understand that shift and to see if the statistical methods I learned in school can actually flag at-risk neighborhoods. Gentrification is hard to pin down, and many of its identifiers sit outside the available data, so this project focuses solely on one of its core pieces: demographic displacement.

To do that, I used R (tidycensus, sf, spdep) to pull 2010–2014 U.S. Census data and engineer local and spatial-spillover features across all 226 populated Census tracts in Hamilton County. From there, I passed the data into Python via reticulate to train a regularized LightGBM model (LGBMClassifier) and use SHAP to explain what drives each tract's risk score.

![Hamilton County Gentrification & Displacement Early-Warning Risk](figures/hamilton_county_risk_map.png)

## Methodology

* **Data & Boundary Harmonization:** American Community Survey (ACS) 5-Year Estimates are pulled for a 2010–2014 baseline and a 2018–2022 evaluation window. Baseline 2010-vintage tracts are apportioned into 2020 tract geometries via the Census Ohio land-area overlap crosswalk, monetary values are CPI-U adjusted to constant 2022 dollars (`1.258`), and educational attainment is measured among the population aged 25+ (`B15003_001`).
* **Feature Set:** 18 strictly leakage-free 2014 baseline predictors are engineered—8 local indicators (median income, median gross rent, median home value, 25+ college-educated share, White population share, vacancy rate, renter-occupied share, and housing density per km²) plus 7 Queen-contiguity neighbor spatial lags and 3 spatial spillover gaps (`rent_gap_14`, `inc_gap_14`, `home_val_gap_14`) built with `spdep`. Net housing-unit change (2014–2022) is excluded from model inputs and used strictly as a post-hoc diagnostic.
* **Target Definition:** Tracts are labeled using a binary gentrification outcome (`49` observed positives; `21.7%` countywide base rate) requiring a lower/moderate-income 2014 baseline (<75th percentile), a top-30% gain in 25+ college-educated share, and above-median rent or home-value growth between 2014 and 2022.
* **Validation & Explainability:** Out-of-fold risk probabilities and SHAP feature attributions are generated via **10×5 repeated stratified K-fold cross-validation** (`RepeatedStratifiedKFold`) so every tract is evaluated exclusively on models that have not seen its label.

## Model Performance

| Metric | Value |
| :--- | :--- |
| **Tracts Scored** | `226` (`0` missing scores) |
| **Observed Gentrified Tracts** | `49` (`0.217` baseline rate) |
| **Out-of-Fold ROC-AUC** | `0.805` |
| **Out-of-Fold PR-AUC** | `0.521` (`2.40x` lift over baseline) |
| **Predicted Risk Range** | `0.031 – 0.912` |
| **Top-10 Hit Rate** | `7 / 10` (`Tracts 10, 9, 17, 27, 26, 269, 264`) |



## Key Insights

* **Over-the-Rhine dominated the top of the rankings.** OTR took the top three risk scores (Tracts 10, 9, and 17; 0.875–0.912), and 7 of the top 10 tracts overall actually gentrified by 2022. Every confirmed hit shared the same baseline profile: heavy renter shares (67%–95%) followed by massive jumps in 25+ college-educated residents (+15 to +29 percentage points).
* **Surrounding neighborhoods mattered more than I expected.** In the SHAP values, 2014 median income acted as the main gatekeeper filtering out affluent suburbs—but right behind it were *neighbor* renter share and *neighbor* housing density, carrying more weight than a tract's own baseline rent.
* **Gentrification didn't always mean new construction.** Two confirmed hits actually *lost* housing stock while gentrifying—Tract 9 in OTR (-6.7% units) and Tract 26 (-10.1% units)—which suggests redevelopment or unit conversions rather than just net-new builds.
* **The 3 false positives in the top 10 exposed real blind spots in Census-only data:**
  * **Tract 22 (Clifton Heights / CUF, 0.845):** Added the most housing in the top 10 (+149 units / +10.8%) with only a +4.5 pp education shift. The model basically mistook UC student-housing construction for legacy-resident displacement.
  * **Tract 18 (0.846):** Scored near the top despite shrinking (-5.3% units) and losing college-educated share (-5.0 pp). On 2014 baseline numbers alone, dense low-income tracts facing disinvestment look almost identical to tracts about to heat up.
  * **Tract 37 (0.823):** Looks less like a miss and more like a watch-list tract. It had a 91% renter share, a +$450 rent gap compared to its neighbors, and a +8.3 pp education gain that fell just short of the 2022 cutoff.
    
![SHAP Feature Attribution: Hamilton County Displacement Risk](figures/shap_summary.png)

### Top-10 Highest-Risk Tract Diagnostics

| Rank | Tract | Risk | Renter Share | Unit Change | Edu Shift (25+) | Housing Stock Change* | Target |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- | :---: |
| 1 | **10** (Over-the-Rhine) | `0.912` | `78.1%` | `+34.0` (`+2.8%`) | `+28.8` pp | Stable Stock | `1` |
| 2 | **9** (Over-the-Rhine) | `0.883` | `78.1%` | `-76.0` (`-6.7%`) | `+15.2` pp | Stock Contraction (5%+ Decrease) | `1` |
| 3 | **17** (Over-the-Rhine) | `0.875` | `94.7%` | `+96.0` (`+10.2%`) | `+27.6` pp | Stable Stock | `1` |
| 4 | **27** | `0.848` | `66.8%` | `+22.0` (`+2.4%`) | `+22.2` pp | Stable Stock | `1` |
| 5 | **18** | `0.846` | `59.6%` | `-49.1` (`-5.3%`) | `-5.0` pp | Stock Contraction (5%+ Decrease) | `0` |
| 6 | **22** (Clifton Heights / CUF) | `0.845` | `68.0%` | `+149.1` (`+10.8%`) | `+4.5` pp | Stable Stock | `0` |
| 7 | **37** | `0.823` | `91.0%` | `-18.0` (`-1.4%`) | `+8.3` pp | Stable Stock | `0` |
| 8 | **26** | `0.822` | `87.5%` | `-165.0` (`-10.1%`) | `+18.4` pp | Stock Contraction (5%+ Decrease) | `1` |
| 9 | **269** | `0.804` | `77.9%` | `+49.0` (`+3.0%`) | `+18.2` pp | Stable Stock | `1` |
| 10 | **264** | `0.803` | `85.7%` | `+71.0` (`+5.6%`) | `+26.7` pp | Stable Stock | `1` |

**Cutoffs are asymmetric (-5% contraction, +15% growth): losing 5% of units shows teardowns or disinvestment. Gaining 15% shows genuine building booms beyond routine infill and Census noise. None of the highest-risk tracts had major housing stock growth.*

*Full tract GEOIDs, spatial rent gaps, choropleth map, and code are available in the knitted HTML report.*

## Limitations

A single county is a small dataset—226 tracts and 49 positive cases don't give a tree model much room to work with. Even with shallow trees (`max_depth = 3`, `num_leaves = 7`) and repeated cross-validation, rankings and SHAP values are noisier than they'd be across a multi-metro sample.

Census data also only gets you so far:
* **It can't tell students from gentrifiers.** Dense, renter-heavy corridors near UC (like Tract 22) look like high-risk displacement zones even when the turnover is mostly college housing.
* **Unit loss is ambiguous.** Both confirmed gentrification (Tracts 9 and 26) and disinvestment (Tract 18) lost housing stock—Census counts alone can't separate gut-rehabs and unit conversions from demolitions.
* **It tracks neighborhood shifts, not evictions.** ACS 5-year estimates lag the market and rely on land-area interpolation to bridge 2010 and 2020 tract boundaries, so this measures demographic pressure rather than direct involuntary displacement.

## What I'd Add Next

If I push this past a single-county prototype, three additions would fix most of those blind spots:

1. Pull in Hamilton County Auditor and city records—building permits, demolitions, sales velocity, and eviction filings—to separate active redevelopment from abandonment and tie scores to actual displacement.
2. Add distance to UC and downtown (`sf::st_distance`) alongside student and group-quarters share to filter out university false positives like CUF.
3. Parameterize the R Markdown pipeline to pool comparable Midwest metros and evaluate with Spatial Group K-Fold, reducing small-sample variance and testing whether the model generalizes outside Cincinnati.

## Tech Stack

* **Data & Spatial Workflow (R):** R, R Markdown (`knitr`, `rmarkdown`, `reticulate`), `tidycensus`, `sf`, `spdep`, `tmap`, `tidyverse`, `cli`
* **Modeling & Explainability (Python):** Python, `lightgbm` (`LGBMClassifier`), `scikit-learn`, `shap`, `matplotlib`, `pandas`, `numpy`
* **Data Sources:** U.S. Census Bureau American Community Survey (ACS 5-Year Estimates), TIGER/Line Census Tracts, & 2010–2020 Tract Relationship Crosswalk
* **Reporting:** Standalone knitted HTML report published via GitHub Pages

## Reproducibility

### Prerequisites
* **R (4.2+)** and **Python (3.9+)** configured for `reticulate`.
* A free **U.S. Census Bureau API key** (available at [api.census.gov](https://api.census.gov/data/key_signup.html)).

### Steps
1. **Clone the repository:**
   ```bash
   git clone https://github.com/sokar5555/hamilton-displacement-warning.git
   cd hamilton-displacement-warning
   ```
2. **Install R and Python dependencies:**
   ```r
   install.packages(c("rmarkdown", "knitr", "reticulate", "tidycensus", "sf", "spdep", "tmap", "tidyverse", "cli"))
   ```
   ```bash
   pip install -r requirements.txt
   ```
3. **Register the Census API key:**
   ```r
   tidycensus::census_api_key("YOUR_CENSUS_API_KEY", install = TRUE)
   ```
4. **Knit the report:**
   ```r
   rmarkdown::render("hamilton-displacement-warning.Rmd")
   ```
   *ACS data retrieval, 2010→2020 boundary harmonization, spatial feature engineering, 10×5 repeated out-of-fold LightGBM validation, SHAP attribution, and report figures are executed end-to-end when the document is knitted. If multiple Python environments are installed, the target interpreter can be set via `RETICULATE_PYTHON` prior to rendering.*
