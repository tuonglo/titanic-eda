# =============================================================================
# Titanic Survival: Exploratory Data Analysis in Julia
#
# Question: which factors affected a passenger's chance of surviving?
# Run from the project folder with:   julia --project=. eda.jl
# Charts are written to plots/ (interactive .html + static .png)
# =============================================================================

# -----------------------------------------------------------------------------
# Task 1: Import libraries
# -----------------------------------------------------------------------------
using CSV, DataFrames, Statistics, PlotlyJS

# Save a chart as interactive HTML, and as PNG for the README.
# PNG export uses Kaleido, which occasionally fails on some machines,
# so a failure there only warns instead of stopping the script.
mkpath("plots")
function save_chart(p, name)
    savefig(p, joinpath("plots", name * ".html"))
    try
        savefig(p, joinpath("plots", name * ".png"); width = 900, height = 550)
    catch err
        @warn "PNG export failed for $name (HTML was saved)" exception = err
    end
    return p
end

# -----------------------------------------------------------------------------
# Task 2: Import the dataset (Kaggle's Titanic training set, 891 passengers)
# -----------------------------------------------------------------------------
const DATA_URL = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
isfile("titanic.csv") || download(DATA_URL, "titanic.csv")
raw = CSV.read("titanic.csv", DataFrame)

# -----------------------------------------------------------------------------
# Task 3: Basic statistical information
# -----------------------------------------------------------------------------
println("Size (rows, cols): ", size(raw))
show(describe(raw), allcols = true); println()
baseline = mean(raw.Survived)
println("Baseline survival rate: ", round(baseline, digits = 3))

# -----------------------------------------------------------------------------
# Task 4: Filter unique entries (remove duplicate rows)
# -----------------------------------------------------------------------------
df = unique(raw)
println("Duplicate rows removed: ", nrow(raw) - nrow(df))

# -----------------------------------------------------------------------------
# Task 5: Drop unnecessary columns
#   PassengerId: just a row number    Name/Ticket: (almost) unique per person
#   Cabin: 77% missing, too sparse to impute
# -----------------------------------------------------------------------------
df = select(df, Not([:PassengerId, :Name, :Ticket, :Cabin]))

# -----------------------------------------------------------------------------
# Task 6: Column-wise count of missing data
# -----------------------------------------------------------------------------
println("Missing values per column:")
show(mapcols(col -> count(ismissing, col), df)); println()

# -----------------------------------------------------------------------------
# Task 7: Data imputation
#   Age (20% missing): median, which is robust to the long tail of older ages
#   Embarked (2 missing): mode, the most common port
# Statistics are computed BEFORE filling, so the fill values don't bias them.
# -----------------------------------------------------------------------------
median_age = median(skipmissing(df.Age))
port_counts = sort(combine(groupby(dropmissing(df, :Embarked), :Embarked), nrow => :count),
                   :count, rev = true)
most_common_port = port_counts.Embarked[1]
println("Median age: $median_age   Mean age: ", round(mean(skipmissing(df.Age)), digits = 1))
println("Most common port: $most_common_port ($(port_counts.count[1]) passengers)")

df.Age = coalesce.(df.Age, median_age)
df.Embarked = coalesce.(df.Embarked, most_common_port)
disallowmissing!(df)

# -----------------------------------------------------------------------------
# Task 8: Unique column entries -> categorical vs continuous
# -----------------------------------------------------------------------------
println("Distinct values per column:")
show(mapcols(col -> length(unique(col)), df)); println()

# Readable labels for charts
df.Outcome = ifelse.(df.Survived .== 1, "Survived", "Died")
df.Class = string.(df.Pclass)

# -----------------------------------------------------------------------------
# Task 9: Bar plots: survival rate by sex, class, and both
# -----------------------------------------------------------------------------
by_sex = combine(groupby(df, :Sex), :Survived => mean => :SurvivalRate)
save_chart(plot(bar(x = by_sex.Sex, y = by_sex.SurvivalRate),
                Layout(title = "Survival rate by sex", yaxis_title = "Survival rate",
                       yaxis_range = [0, 1])),
           "01_survival_by_sex")

by_class = sort(combine(groupby(df, :Class), :Survived => mean => :SurvivalRate), :Class)
save_chart(plot(bar(x = by_class.Class, y = by_class.SurvivalRate),
                Layout(title = "Survival rate by ticket class", xaxis_title = "Class",
                       yaxis_title = "Survival rate", yaxis_range = [0, 1])),
           "02_survival_by_class")

by_both = sort(combine(groupby(df, [:Class, :Sex]), :Survived => mean => :SurvivalRate), :Class)
save_chart(plot(by_both, x = :Class, y = :SurvivalRate, group = :Sex, kind = "bar",
                Layout(title = "Survival rate by class and sex", barmode = "group",
                       xaxis_title = "Class", yaxis_title = "Survival rate",
                       yaxis_range = [0, 1])),
           "03_survival_by_class_and_sex")

# -----------------------------------------------------------------------------
# Task 10: Box plots: age and fare by outcome
# -----------------------------------------------------------------------------
save_chart(plot(df, x = :Outcome, y = :Age, kind = "box",
                Layout(title = "Age by outcome", yaxis_title = "Age")),
           "04_box_age")
save_chart(plot(df, x = :Outcome, y = :Fare, kind = "box",
                Layout(title = "Fare by outcome (log scale)", yaxis_title = "Fare (Â£)",
                       yaxis_type = "log")),
           "05_box_fare")

# -----------------------------------------------------------------------------
# Task 11: Violin plots: full age distribution, then split by sex
# -----------------------------------------------------------------------------
save_chart(plot(df, x = :Outcome, y = :Age, kind = "violin", spanmode = "hard",
                Layout(title = "Age distribution by outcome", yaxis_title = "Age")),
           "06_violin_age")
save_chart(plot(df, x = :Outcome, y = :Age, group = :Sex, kind = "violin", spanmode = "hard",
                Layout(title = "Age distribution by outcome and sex", yaxis_title = "Age",
                       violinmode = "group")),
           "07_violin_age_by_sex")

# -----------------------------------------------------------------------------
# Task 12: Correlation matrix
#   Sex -> Female (1/0). Pclass kept: it's ordinal. Embarked left out: it's
#   nominal (no order), so coding it as numbers would be meaningless.
# -----------------------------------------------------------------------------
df.Female = ifelse.(df.Sex .== "female", 1, 0)
cols = [:Survived, :Pclass, :Female, :Age, :SibSp, :Parch, :Fare]
C = cor(Matrix(df[:, cols]))
println("Correlation with Survived:")
for (name, r) in zip(cols, C[1, :])
    println("  ", rpad(string(name), 9), round(r, digits = 2))
end

# -----------------------------------------------------------------------------
# Task 13: Correlation plot (heatmap)
# -----------------------------------------------------------------------------
labels = string.(cols)
save_chart(plot(heatmap(z = C, x = labels, y = labels,
                        colorscale = [[0, "#2166ac"], [0.5, "#f7f7f7"], [1, "#b2182b"]], zmin = -1, zmax = 1,
                        text = round.(C, digits = 2), texttemplate = "%{text}"),
                Layout(title = "Correlation matrix", yaxis_autorange = "reversed",
                       width = 700, height = 620)),
           "08_correlation_matrix")

println("\nDone. Charts saved to plots/")
