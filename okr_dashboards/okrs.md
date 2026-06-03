You can use a coding agent to create the dashboards we discussed using the following prompt below. I tried to include some obvious queries in addition to the queries you asked for, and I named the queries functionally (e.g. models rather than feature views). The prompt has some specific context placeholders that may or may not be necessary, like the location of the metadata. You will need to tag your features to see the pipeline from r\&d to production. I also used a specific color scheme for the dashboard. You can edit the OKRs (highlighted).

There are 7 charts: 

1,2. OKR Progression;   
3\. Feature Re-Use Trend;   
4\. Pipeline Lifecycle Funnel;   
5\. Feature Duplication Waste Factor;   
6\. Model Time to Market Velocity; and   
7\. ROI Efficiency Ratio.

Here are a few more considerations that I included in the prompt:

Defined a Deterministic Reference Schema: LLMs hallucinate table structures when given vague constraints like "read dynamically from information\_schema". We hardcoded standard logical table definitions (hs\_feature\_views, hs\_features, hs\_metric\_mappings, etc.) so the generated SQL executes flawlessly without syntax errors.

Strict Superset 6.0 Layout Format: Added an explicit JSON dashboard layout blueprint constraint to force Claude to output the actual Dashboard Grid/Row/Column architecture alongside individual chart configurations.

Explicit Query Edge Cases: Forced handling of zero-division errors for formulas (like the Waste Factor) and explicitly defined how DATEDIFF logic should aggregate across multiple states using conditional aggregation (CASE WHEN).

Token Enforcement in JSON Snippets: Standardized the exact JSON structure Superset uses for custom colors (color\_picker or shared\_label\_colors) so the design system is truly machine-readable.

**You Can Copy and Paste the following Claude Code Prompt:**

You are an expert Data Engineer, Analytics Engineer, and Apache Superset 6.0 Solutions Architect. Your task is to generate production-ready SQL queries, exact Apache Superset slice configurations, and dashboard layout JSON structures based on the strict technical specifications provided below.

**\#\#\# 1\. TARGET ENVIRONMENT & DATABASE CONSTRAINTS**

\* \*\*BI Platform:\*\* Apache Superset 6.0

\* \*\*Database Engine:\*\* MySQL (Directly querying Hopsworks RonDB metadata tables)

\* \*\*Schema Enforcement:\*\* You must write queries against the following logical schema definitions. Do not invent tables outside this scope:

  \- \`hs\_feature\_views\`: Fields (\`id\`, \`name\`, \`version\`, \`status\_tag\`, \`created\_at\`, \`updated\_at\`)

  \- \`hs\_features\`: Fields (\`id\`, \`name\`, \`feature\_group\_id\`, \`status\_tag\`, \`created\_at\`)

  \- \`hs\_feature\_group\_mapping\`: Fields (\`feature\_view\_id\`, \`feature\_group\_id\`)

  \- \`hs\_feature\_metrics\`: Fields (\`feature\_id\`, \`metric\_id\`, \`metric\_value\`, \`timestamp\`)

  \- \`hs\_metric\_mappings\`: Fields (\`metric\_id\`, \`metric\_name\_text\`, \`metric\_unit\`)

  \- \`hs\_infrastructure\_costs\`: Fields (\`team\_tag\`, \`annual\_run\_rate\`, \`inference\_hits\`)

\* \*\*Metric Encoding Rule:\*\* All metric names are stored as integers (\`metric\_id\`). You must explicitly \`INNER JOIN hs\_metric\_mappings\` on \`metric\_id\` to filter or group by human-readable text strings.

\* \*\*Entity Mapping:\*\* Total unique machine learning models EQUALS \`COUNT(DISTINCT feature\_view\_id)\`.

**\#\#\# 2\. BRAND IDENTITY & DESIGN TOKEN SYSTEM**

Enforce these HEX codes across all charts, text blocks, and JSON components. Do not use generic color strings (e.g., "blue"):

\* \`PRIMARY\_ACCENT\_1\`: \`\#F58025\` (KPIs, main bars, focus points)

\* \`PRIMARY\_ACCENT\_2\`: \`\#EF6A00\` (Secondary bars, risk elements)

\* \`SECONDARY\_ACCENT\`: \`\#0069AA\` (Trend lines, gauges, highlights)

\* \`STRUCTURAL\_TEXT\`:  \`\#333F48\` (Navigation, text, dark backgrounds)

\* \`NEUTRAL\_ACCENT\`:   \`\#484848\` (Sub-headers, borders, dividers)

\* \`CONTRAST\_TEXT\`:    \`\#FFFFFF\` (Text sitting on primary accents)

**\#\#\# 3\. GLOBAL CY 2027 OKR TARGETS**

Hardcode these static evaluation targets directly within your SQL wrappers (as target aliases) or Superset KPI goal parameters:

\* \*\*Features Target:\*\* 1,000 features

\* \*\*Models (Feature Views) Target:\*\* 20 models

\#\#\# 4\. DASHBOARD ARCHITECTURE & SPECIFIC CHART REQUIREMENTS

\#\#\#\# TAB 1: CIO EXECUTIVE OVERVIEW

\* \*\*Chart 1.1 & 1.2: OKR Progression Panels\*\*

  \- \*Query:\* Count unique features tagged 'production' and unique Feature Views tagged 'production'. Provide the current count alongside the static targets (1,000 and 20).

  \- \*Superset Type:\* Big Number with Trendline.

\* \*\*Chart 1.3: Historical Feature Reuse Trend\*\*

  \- \*Query:\* Generate a monthly aggregation of feature counts mapped across active Feature Views over a historical timeline using \`created\_at\`.

  \- \*Superset Type:\* Time-series Line Chart (Color: \`\#0069AA\`).

\* \*\*Chart 1.4: Pipeline Lifecycle Funnel\*\*

  \- \*Query:\* Aggregate counts of features/models grouped by \`status\_tag\` ordered exactly by lifecycle sequence: \`rnd\` \-\> \`uat\` \-\> \`qa\` \-\> \`production\`.

  \- \*Superset Type:\* Funnel Chart.

\* \*\*Chart 1.5: Feature Duplication Waste Factor\*\*

  \- \*Formulas:\*

    \`Waste Factor \= 1 \- (COUNT(DISTINCT name) / COUNT(name))\`

    \`Wasted Spend \= Waste Factor \* annual\_run\_rate\`

  \- \*Query Requirements:\* Group features by \`team\_tag\`, execute the formula safely protecting against division-by-zero, map integer metric IDs to text names, and sort by highest wasted spend.

  \- \*Superset Type:\* Horizontal Bar Chart (Color: \`\#F58025\`).

\* \*\*Chart 1.6: Model Time-to-Market (TTM) Velocity\*\*

  \- \*Query:\* Calculate \`DATEDIFF()\` between the earliest timestamp where a feature view was logged as \`rnd\` versus its final timestamp logged as \`production\`. Aggregate to find the global average days to deploy.

  \- \*Superset Type:\* Gauge Chart (Range: 0-180 days, Target Marker: 30 days).

\* \*\*Chart 1.7: AI ROI Efficiency Ratio\*\*

  \- \*Query:\* Calculate downstream \`inference\_hits\` per dollar spent on feature engineering using data from \`hs\_infrastructure\_costs\`. Resolve names through \`hs\_metric\_mappings\`.

  \- \*Superset Type:\* Mixed Chart.

\#\#\#\# TAB 2: DATA ANALYST DRILL-DOWN

\* \*\*Chart 2.1: Orphaned Features Storage Cost\*\*

  \- \*Query:\* Identify active features in production feature groups that have zero mappings inside \`hs\_feature\_group\_mapping\` to any active Feature View. Sum their recorded RonDB size from the metrics table (resolving the integer ID for "storage\_size\_bytes").

  \- \*Superset Type:\* Table View with individual rows and a summary total.

\* \*\*Chart 2.2: Feature Group Hot-Spotting (Blast Radius Risk)\*\*

  \- \*Query:\* Count downstream consuming Feature Views per Feature Group ID. Rank descending to expose architectural single points of failure.

  \- \*Superset Type:\* High-contrast Bar Chart (Color: \`\#EF6A00\`).

\* \*\*Chart 2.3: Pipeline Stagnation Alert Grid\*\*

  \- \*Query:\* List all model and feature names currently sitting in \`uat\` or \`qa\` status tags where the \`updated\_at\` timestamp is greater than 45 days from the current system date (\`NOW()\`).

  \- \*Superset Type:\* Table View with conditional formatting rules enabled.

\---

\#\#\# 5\. OUTPUT DELIVERABLE FORMAT

For every single chart, you must output exactly this Markdown structural block. Do not combine charts, do not omit fields, and do not use pseudo-code. All SQL must be valid, ANSI-compliant MySQL code.

\`\`\`markdown

\#\#\# \[Chart Number & Chart Name\]

\#\#\#\# 1\. ANSI-Compliant MySQL Query

\`\`\`sql

\-- Your optimized MySQL code here

\-- Ensure all explicit integer-to-text mapping joins are fully written out

\`\`\`

\#\#\#\# 2\. Apache Superset Configuration

\* \*\*Chart Type:\*\* \[Exact Superset Chart Plugin Name\]

\* \*\*Time Column & Grain:\*\* \[Specify column and grain, or 'None'\]

\* \*\*Dimensions / Group By:\*\* \[Specify dimensions\]

\* \*\*Metrics:\*\* \[Specify exact aggregation formulas used in Superset UI\]

\* \*\*Filters:\*\* \[Specify any dashboard-level or slice-level hardcoded filters\]

\#\#\#\# 3\. Apache Superset 6.0 JSON Overrides Snippet

\`\`\`json

{

  "color\_picker": {

    "r": 245,

    "g": 128,

    "b": 37,

    "a": 1

  },

  "shared\_label\_colors": {

    "Metric Name": "\#HEXCODE"

  },

  "y\_axis\_format": "$,.2f",

  "show\_legend": true

}

\`\`\`

\---

\`\`\`

\#\#\# 6\. DASHBOARD LAYOUT SCHEMATIC

Conclude your output by providing an Apache Superset Dashboard Layout JSON snippet specifying the positional configuration of rows, columns, and markdown headers to organize Tab 1 and Tab 2 into a professional matrix.
