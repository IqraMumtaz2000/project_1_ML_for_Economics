# Power BI dashboard guide

This guide turns the star-schema export in `output/power_bi_export/` into a working dashboard. It assumes Power BI Desktop (free, Windows) and no prior experience. Expect 30 to 45 minutes on a first build.

## 1. What the export contains

| File | Role | Grain |
|---|---|---|
| `fact_expenditure.csv` | Fact table | One row per person (DUPERSID) |
| `dim_poverty.csv` | Dimension | POVCAT22 code to label |
| `dim_insurance.csv` | Dimension | INSCOV22 code to label |
| `dim_health.csv` | Dimension | RTHLTH53 code to label |

The fact table carries annual expenditure (TOTEXP22), the diabetes indicator (DIABDX_M18), comorbidity count, age, an age band, and the three dimension keys. If you later run the pipeline on real MEPS, the same files regenerate with identical structure, so the dashboard refreshes without rework.

You can also import `output/table4_causal_estimates.csv` and `output/table6_mc_summary.csv` as standalone tables for the causal results page; they need no relationships.

## 2. Load the data

1. Open Power BI Desktop, choose Get data, then Text/CSV, and load all four files from `power_bi_export/`.
2. In Power Query (Transform data), check the column types: TOTEXP22 should be Decimal Number, DIABDX_M18 and the dimension keys Whole Number, age_band Text.
3. Close and Apply.

## 3. Set the relationships

Open Model view. Power BI may guess some relationships; verify all three by dragging the key from the fact table to its dimension:

- `fact_expenditure[POVCAT22]` to `dim_poverty[POVCAT22]`
- `fact_expenditure[INSCOV22]` to `dim_insurance[INSCOV22]`
- `fact_expenditure[RTHLTH53]` to `dim_health[RTHLTH53]`

Each should be many-to-one, single direction, with the dimension on the one side.

## 4. Create the measures

Select the fact table, choose New measure, and add these one at a time.

```DAX
Persons = COUNTROWS(fact_expenditure)

Total spending = SUM(fact_expenditure[TOTEXP22])

Mean spending = AVERAGE(fact_expenditure[TOTEXP22])

Median spending = MEDIAN(fact_expenditure[TOTEXP22])

Diabetes prevalence =
DIVIDE(
    CALCULATE([Persons], fact_expenditure[DIABDX_M18] = 1),
    [Persons]
)

Mean spending diabetes =
CALCULATE([Mean spending], fact_expenditure[DIABDX_M18] = 1)

Mean spending no diabetes =
CALCULATE([Mean spending], fact_expenditure[DIABDX_M18] = 0)

Unadjusted gap = [Mean spending diabetes] - [Mean spending no diabetes]

Share zero spenders =
DIVIDE(
    CALCULATE([Persons], fact_expenditure[TOTEXP22] = 0),
    [Persons]
)
```

Format the dollar measures as currency with zero decimals and the two shares as percentages.

## 5. Build the pages

**Page 1, Population overview.** Four cards across the top: Persons, Mean spending, Median spending, Share zero spenders. Below, a histogram of TOTEXP22 (use a clustered column chart with TOTEXP22 in bins: right-click the field, New group, bin size 2500) and a bar chart of Mean spending by age_band. Add slicers for poverty_label, insurance_label and health status.

**Page 2, Diabetes gap.** Cards for Diabetes prevalence and Unadjusted gap. A clustered bar of Mean spending by age_band with DIABDX_M18 as the legend. A matrix with age_band on rows and the two conditional means as values. The point of this page is that the raw gap is enormous and varies by strata; keep the title honest, for example "Unadjusted spending gap (not a causal estimate)".

**Page 3, Causal estimates.** Import `table4_causal_estimates.csv`. Build a bar chart of `estimate` by `estimator`, sorted by estimate, and add a constant line at the true ATE (5,834) via the Analytics pane. Add a table visual showing estimate, SE and bias percent. One text box: "Bars are estimates from the same data; the line is the known truth. Only the doubly robust and forest estimators land near it."

**Page 4, Monte Carlo.** Import `table6_mc_summary.csv`. A bar chart of coverage_95 by estimator with a constant line at 0.95, and a second bar chart of rmse by estimator. This page makes the reliability argument in two visuals.

## 6. Presentation notes

Keep one message per page and put it in the page title. Use a single accent color for diabetes throughout so the legend never needs relearning. Because the fact table is person-level, every slicer works on every visual without extra modeling; that is the payoff of the star schema.

A final caution for anyone who inherits the file: pages 1 and 2 describe the data, and only page 3 speaks causally. In the synthetic benchmark the truth line is exact. On real MEPS there is no truth line, and the causal page should present the DML-IRM interval with the identification assumptions stated next to it.
