# Gull & Grind Sales Dashboard

**ECON 2P36 — Final Project**

---

<details open>
<summary><strong>What the app does</strong></summary>

Optimized for the operations analyst at Gull & Grind's head office, this Streamlit dashboard provides a company-wide view of performance across five Niagara locations, explores the factors associated with demand and provides a flexible sales outlook for 2026.

The dashboard uses the three supplied datasets: historical daily sales (2022–2025), store information and the 2026 operating calendar. These are simulated business data, not a live feed. All sales are in Canadian dollars.

</details>

---

<details>
<summary><strong>How to use each page</strong></summary>

**Navigation:** The page is designed with many intuitive navigation options, including the top ribbon or optional sidebar. The reporting filter bar selects locations, date range and performance measure across applicable analytical pages. **Reset & overview** restores all locations, year to date and total sales.

**Overview:** Always shows company-wide year-to-date results as of December 31, 2025, with links to the detailed pages and a drop-down to expand the store location map. Overview can be used for reviewing summaries of total sales, customers, sales per customer and customers per staff hour against the equivalent prior-year period.

**Sales Performance:** Compare total sales, customers or product-category sales daily, weekly or monthly; view individual stores and expand the prior-year comparison.

**Demand Patterns:** Compare average performance on open days by weekday, month, holiday, festival/event or Brock academic session.

**Weather & Demand:** Explore the relationship between temperature and the selected measure by location; compare rainy with dry open days.

**Operational Efficiency:** Compare spending per customer and customers per staff hour. Examine promotion-day performance relative to ordinary days at the same store and on the same weekday.

**2026 Sales Outlook:** Compare 2025 actual sales with 2026 projections by week or month and by location. Adjust the temperature scenario, expand forecast details and model reliability, and download the selected forecasts.

**About the Data:** Review dataset coverage, store operating schedules, data-quality checks, indicator definitions and analytical limitations.

</details>

---

<details>
<summary><strong>Forecast method and model fit</strong></summary>

The locations serve different markets, so I evaluated forecasts store by store, training on 2022–2024 and validating on 2025. I compared seasonal averages, regression with and without a time trend, previous-year sales, an ensemble, weather-normalized previous-year sales, random forest and gradient boosting.

I selected methods based on validation performance and simplicity. Downtown's ensemble achieved 5.68% MAPE versus 5.71% for seasonal averages, so I chose the simpler method.

### Selected models

The seasonal method estimates sales from the same store, month and weekday, falling back to weekday or store averages where necessary. The previous-year method uses the same weekday 52 weeks earlier; a store-specific regression without a time trend supplies predictions when a comparable open-day observation is unavailable. The selected methods were refitted using available historical data through 2025.

Historical R² measures how closely fitted or comparable historical predictions match observed sales; values closer to one indicate better historical fit, not necessarily better forecasting. Sample coverage differs by method. Weekly MAPE measures average absolute percentage forecast error across store-weeks with positive actual sales; lower is better.

The selected combination achieved **12.25% weekly validation MAPE** versus 13.59% for the previous-year method across all stores. This is not the 2026 accuracy score; selecting and evaluating models on 2025 may introduce optimism. All selected methods underestimated aggregate validation sales. Clifton Hill has greater uncertainty because of its shorter history.
<details>

<summary>View model selection and validation results</summary>

| Location | Selected model | Historical R² | Validation MAPE |
|---|---|---:|---:|
| Brock University Campus | Previous year | 0.7399 | 9.15% |
| Downtown St. Catharines | Seasonal | 0.6207 | 5.71% |
| Niagara Falls Clifton Hill | Previous year | 0.5658 | 25.29% |
| Niagara-on-the-Lake | Previous year | 0.7258 | 7.83% |
| Port Dalhousie Waterfront | Seasonal | 0.6325 | 13.82% |

</details>

### Weather, closures and the scheduled price increase

Typical weather uses 2022–2025 monthly average high temperatures and precipitation. Store-specific regressions adjust sales for changes in temperature, holding precipitation and calendar conditions constant. Baseline seasonal and previous-year predictions retain historical weather influences; scenarios are associations, not causal effects.

The 2026 operating calendar determines closures; closed dates receive zero forecasts, and all predictions are nonnegative. From April 1, 2026, sales predictions are multiplied by 1.03 once for the scheduled price increase, assuming unchanged purchase quantities.

The default forecast projects **$3.818 million in 2026 sales** (+1.4% versus recorded 2025 sales). `forecast_2026.csv` contains 1,825 unique store-date records with no missing forecasts and the required columns: `date`, `store_id`, `forecast_total_sales`. Weather scenarios do not overwrite this baseline.

</details>

---

<details>
<summary><strong>Closed days and missing values</strong></summary>

Of 6,438 recorded store-days, 5,327 were open and 1,111 were closed. Closed days are genuine zeros but are excluded from open-day averages. Clifton Hill opened May 17, 2024; earlier dates are not missing records. Port Dalhousie operates seasonally.

Eight open store-days have missing customers and sales (all categories and total). These are excluded where needed, not replaced with zeros. Thirty missing temperature records span seven dates and are excluded when temperature is required. Blank holiday/event indicators mean no recorded holiday/event. No duplicate historical store-date combinations were found.

Sales per customer is total sales divided by total customers on comparable records; customers per staff hour uses the same aggregate-ratio principle. This gives appropriate weight to busy days rather than averaging daily ratios equally. Zero denominators are excluded. Year-over-year comparisons may reflect store openings; reported promotion and weather relationships are descriptive, not causal.

</details>

---

<details>
<summary><strong>AI-use statement</strong></summary>

I used ChatGPT throughout this project to generate and revise substantial portions of Python code, debug errors, explore forecasting methods, interpret diagnostics, refine the interface and keep track of changes and draft the README statement based on its knowledge of the work done together. I developed the project incrementally in GitHub Codespaces, ran tests, reviewed outputs and made decisions about performance measures, model selection, assumptions and user experience. I reviewed the proposed changes and remain responsible for the submitted work. The analysis and forecast use only the supplied course data.

</details>