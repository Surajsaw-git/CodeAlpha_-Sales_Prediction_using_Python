# Data Dictionary — Sales Prediction using Machine Learning

This document describes the attributes present in the advertising sales dataset.

---

## Original Features

| Column | Data Type | Description | Example |
|---|---|---|---|
| `TV` | Float | Advertising budget allocated to TV media (in thousands of dollars). | `230.1` |
| `Radio` | Float | Advertising budget allocated to Radio media (in thousands of dollars). | `37.8` |
| `Newspaper` | Float | Advertising budget allocated to Newspaper media (in thousands of dollars). | `69.2` |
| `Sales` | Float | Product sales volume (Target Variable, in thousands of units). | `22.1` |

---

## Engineered Features

| Feature | Data Type | Source/Derivation | Purpose |
|---|---|---|---|
| `Total_Budget` | Float | `TV + Radio + Newspaper` | Captures overall marketing campaign size |
| `TV_Budget_Ratio` | Float | `TV / Total_Budget` | Proportion of budget allocated to TV media |
| `Radio_Budget_Ratio` | Float | `Radio / Total_Budget` | Proportion of budget allocated to Radio media |
| `Newspaper_Budget_Ratio` | Float | `Newspaper / Total_Budget` | Proportion of budget allocated to Newspaper media |
