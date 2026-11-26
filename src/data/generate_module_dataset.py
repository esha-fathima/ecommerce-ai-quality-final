
import pandas as pd
from pathlib import Path

# Save dataset in the project's raw data folder
ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "data" / "raw" / "module_metrics.csv"

# Simulated software metrics for each e-commerce module
data = [
    {
        "module": "Login",
        "loc": 450,
        "cyclomatic_complexity": 8,
        "code_churn": 35,
        "commits": 18,
        "developers": 2,
        "past_bugs": 1,
        "test_coverage": 88
    },
    {
        "module": "Search",
        "loc": 620,
        "cyclomatic_complexity": 12,
        "code_churn": 75,
        "commits": 32,
        "developers": 3,
        "past_bugs": 4,
        "test_coverage": 72
    },
    {
        "module": "Cart",
        "loc": 800,
        "cyclomatic_complexity": 15,
        "code_churn": 90,
        "commits": 40,
        "developers": 3,
        "past_bugs": 5,
        "test_coverage": 65
    },
    {
        "module": "Checkout",
        "loc": 1100,
        "cyclomatic_complexity": 22,
        "code_churn": 140,
        "commits": 55,
        "developers": 4,
        "past_bugs": 9,
        "test_coverage": 48
    },
    {
        "module": "Payment",
        "loc": 950,
        "cyclomatic_complexity": 25,
        "code_churn": 160,
        "commits": 65,
        "developers": 4,
        "past_bugs": 12,
        "test_coverage": 40
    },
    {
        "module": "Inventory",
        "loc": 700,
        "cyclomatic_complexity": 14,
        "code_churn": 65,
        "commits": 28,
        "developers": 2,
        "past_bugs": 3,
        "test_coverage": 78
    },
    {
        "module": "Orders",
        "loc": 850,
        "cyclomatic_complexity": 18,
        "code_churn": 105,
        "commits": 46,
        "developers": 3,
        "past_bugs": 7,
        "test_coverage": 58
    },
    {
        "module": "Coupons",
        "loc": 400,
        "cyclomatic_complexity": 10,
        "code_churn": 45,
        "commits": 20,
        "developers": 2,
        "past_bugs": 2,
        "test_coverage": 82
    }
]

df = pd.DataFrame(data)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT, index=False)

print("Module dataset created successfully!")
print(f"Total modules: {len(df)}")
print(f"Saved to: {OUTPUT}")
print(df[["module", "loc", "past_bugs", "test_coverage"]])
