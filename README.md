# Automobile Data Preprocessing and Customer-Oriented Vehicle Segmentation

## Overview

This project focuses on analyzing automobile data and identifying vehicle segments using unsupervised machine learning techniques.

Using the UCI Automobile Dataset (1985), the project explores similarities between vehicles based on their technical specifications, dimensions, performance, and other characteristics.

The main objective is to prepare the dataset, reduce its dimensionality, and apply clustering algorithms to discover meaningful groups of automobiles.

## Dataset

- **Source:** UCI Machine Learning Repository
- **Dataset:** Automobile (ID: 10)
- **Observations:** 205 automobiles
- **Original features:** 26

[UCI Automobile Dataset](https://archive.ics.uci.edu/dataset/10/automobile)

## Methodology

The project follows these stages:

1. **Data Understanding:** Inspect the dataset structure, statistics, and missing values.
2. **Data Cleaning:** Handle missing values and correct data types.
3. **Outlier Treatment:** Detect and cap outliers using the Interquartile Range (IQR).
4. **Categorical Encoding:** Apply One-Hot Encoding.
5. **Standardization:** Scale numerical features using StandardScaler.
6. **Exploratory Data Analysis:** Analyze distributions and correlations.
7. **Dimensionality Reduction:** Apply Principal Component Analysis (PCA).
8. **Clustering:** Apply K-means and Hierarchical Agglomerative Clustering (HAC).
9. **Evaluation:** Compare clustering results and examine vehicle groups.

## Technologies and Libraries

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- SciPy
- ucimlrepo

## Project Structure

```text
Automobile/
│
├── automobile/
├── Code/
│   ├── Project.py
│   └── sujet5.py
│
├── figures/
│
├── Report/
│
├── automobile_clustering_results.csv
│
├── imports-85.data
├── imports-85.names
│
├── README.md
└── .gitignore
```

## Installation

Install the required Python libraries:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn scipy ucimlrepo
```

## Execution

Run either Python implementation from the project directory:

```bash
python Code/Project.py
```

or:

```bash
python Code/sujet5.py
```

The scripts retrieve the Automobile dataset from the UCI repository, so an internet connection is required.

## Results

The project produces:
- Data exploration visualizations.
- Correlation analysis.
- PCA representations.
- K-means clustering results.
- Hierarchical clustering results.
- Vehicle cluster assignments exported to CSV.

## Documentation

The `Report` directory contains the project documentation, methodology, and analysis.

## Author

[Your Name]
