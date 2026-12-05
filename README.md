# Who Survived the Titanic? Exploratory Data Analysis in Julia

An exploratory data analysis (EDA) of 891 Titanic passengers, asking one question:
**which factors affected a passenger's chance of survival?**

Built with **Julia**, **DataFrames.jl** and **PlotlyJS.jl**.

## Key findings

Overall, **38%** of passengers in the dataset survived. Measured against that baseline:

1. **Sex was the strongest factor.** 74% of women survived, compared with 19% of men.
2. **Class mattered a lot.** Survival fell from 63% in 1st class to 47% in 2nd and 24% in 3rd.
3. **Class still matters within each sex.** 97% of 1st-class women survived, but only 50% of 3rd-class women. So the class effect isn't just a side effect of first class having more women.
4. **Children were more likely to survive**, even though age's overall correlation with survival is close to zero (−0.06). The age effect isn't a straight line, so correlation misses it and the violin plots show it.
5. **Fare mostly repeats what class already tells you** (correlation between fare and class: −0.55).

## Survival by sex and class

![Survival rate by class and sex](plots/03_survival_by_class_and_sex.png)

Women survived at a far higher rate than men in every class. Third-class women had about the same chance as a coin toss, while first-class women almost all survived.

## Age

![Age distribution by outcome and sex](plots/07_violin_age_by_sex.png)

Among survivors, both violins bulge near ages 0–10, which shows young children were prioritised. The sharp bulge at 28 is an artifact of imputation: 177 missing ages were filled with the median, 28 (see *Limitations*).

## Correlations

![Correlation matrix](plots/08_correlation_matrix.png)

`Female` (+0.54) and `Pclass` (−0.34) have the strongest correlations with survival. Pclass is negative because a higher number means a *lower* class.

More charts are in [`plots/`](plots/): bar charts by sex and class, plus box plots of age and fare. Each chart is also saved as an `.html` file, which you can open in a browser to hover over the data.

## Method

| Step | What was done |
|---|---|
| Load & inspect | 891 rows, 12 columns; summary statistics with `describe` |
| Duplicates | Checked with `unique`; none found |
| Drop columns | `PassengerId`, `Name`, `Ticket` (identifiers) and `Cabin` (77% missing) |
| Impute | `Age` (20% missing) filled with the **median** (28), which isn't skewed by the long tail of older ages; `Embarked` (2 missing) filled with the **mode** (Southampton) |
| Classify columns | Categorical (Sex, Embarked), ordinal (Pclass), continuous (Age, Fare); this decides which chart fits each one |
| Visualise | Bar, box, violin and heatmap charts |
| Correlate | Sex encoded as 0/1; `Embarked` left out because it has no natural order |

## Limitations

- **Sample, not the whole ship:** 891 of the ~2,224 people aboard (Kaggle's training set).
- **Median imputation** gives 177 passengers the same age. That creates the spike at 28 and weakens any age pattern. A better approach would impute by class and sex.
- **Correlation ≠ causation**, and correlation only captures straight-line relationships.

## Run it yourself

1. Install [Julia](https://julialang.org/downloads/) (1.10 or later).
2. Clone this repository and, from its folder, run:

```bash
julia --project=. -e "using Pkg; Pkg.instantiate()"   # install the exact package versions
julia --project=. eda.jl                              # run the analysis, write the charts to plots/
```

## Data

Kaggle's [Titanic training set](https://www.kaggle.com/c/titanic), derived from Encyclopedia Titanica records. This repo uses the copy hosted by [datasciencedojo/datasets](https://github.com/datasciencedojo/datasets).
