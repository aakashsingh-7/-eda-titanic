# 🔍 Exploratory Data Analysis — Titanic Dataset

> A complete EDA project using Python, Pandas, NumPy, and Seaborn.

**Author:** Aakash Singh  
**GitHub:** [github.com/aakashsingh-7](https://github.com/aakashsingh-7)  
**LinkedIn:** [linkedin.com/in/aakash-singh-85a225389](https://www.linkedin.com/in/aakash-singh-85a225389)

---

## 📌 About the Project

This project performs a full Exploratory Data Analysis (EDA) on the **Titanic dataset** — one of the most well-known datasets in data science. The goal is to uncover patterns, clean the data, engineer useful features, and visualize insights using Python libraries.

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| **Python** | Core programming language |
| **Pandas** | Data loading, cleaning, manipulation |
| **NumPy** | Statistical summaries, correlation matrices |
| **Seaborn** | Data visualizations |
| **Matplotlib** | Plot rendering and saving |

---

## 📁 Project Structure

```
eda_project/
│
├── eda_analysis.py        # Main analysis script
├── requirements.txt       # Python dependencies
├── README.md              # Project documentation
│
└── outputs/               # Generated plots (auto-created)
    ├── eda_plots.png          # 6-panel overview chart
    ├── correlation_heatmap.png
    └── pair_plot.png
```

---

## 🔄 What the Script Does

### 1. Data Loading
- Loads the Titanic dataset directly from a public URL using Pandas

### 2. Data Cleaning
- Detects and reports all missing values with percentages
- Fills missing `Age` values with the **median**
- Fills missing `Embarked` with the **mode**
- Drops `Cabin` column (77% missing — too sparse to use)
- Removes duplicate rows

### 3. Feature Engineering
- `FamilySize` = SibSp + Parch + 1
- `IsAlone` = 1 if travelling alone, else 0
- `AgeGroup` = binned categories (Child, Teen, Adult, Middle-aged, Senior)

### 4. Statistical Analysis
- Full `.describe()` summary
- Survival rates by gender, class
- **Correlation matrix** using NumPy

### 5. Visualizations (Seaborn)
- Survival count plot
- Survival by gender
- Age distribution by survival (KDE + histogram)
- Survival by passenger class
- Fare distribution by class (boxplot)
- Survival rate by family size
- **Correlation heatmap**
- **Pair plot** of key features

---

## 🚀 How to Run

### 1. Clone the repo
```bash
git clone https://github.com/aakashsingh-7/eda-titanic
cd eda-titanic
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the script
```bash
python eda_analysis.py
```

Plots will be saved automatically in the `outputs/` folder.

---

## 📊 Key Findings

- **Overall survival rate:** ~38%
- **Women survived at 74%** vs men at only 19%
- **1st class passengers** had a 63% survival rate vs 24% in 3rd class
- **Children (age < 12)** had higher survival rates than adults
- **Travelling alone** was negatively correlated with survival
- **Fare** had the highest positive correlation with survival among numeric features

---

## 📦 Requirements

```
pandas
numpy
seaborn
matplotlib
```

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).
