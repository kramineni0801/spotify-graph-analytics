# Spotify Graph Analytics & ML Feature Engineering

A graph-based data processing and machine learning workflow designed to transform Spotify artist collaboration data into structured, ML-ready features using Apache Spark, NetworkX, and Spark MLlib.

## Project Overview

This project explores artist collaboration networks, connectivity patterns, and popularity prediction through graph analytics and machine learning.

The workflow integrates batch data ingestion, data preprocessing, graph construction, network centrality analysis, feature engineering, predictive modeling, and clustering.

The primary objective is to demonstrate how interconnected data can be transformed into meaningful features for downstream analytics and machine learning applications.

## Technology Stack

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Apache Spark](https://img.shields.io/badge/Apache_Spark-E25A1C?style=for-the-badge&logo=apachespark&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NetworkX](https://img.shields.io/badge/NetworkX-Graph_Analytics-2C5BB4?style=for-the-badge)
![Spark MLlib](https://img.shields.io/badge/Spark-MLlib-E25A1C?style=for-the-badge)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)

- Python
- Apache Spark
- PySpark
- Spark MLlib
- NetworkX
- Pandas
- Matplotlib
- Jupyter Notebook

## Data Pipeline Architecture

```mermaid
flowchart TD
    A[Artist Metadata] --> C[PySpark Batch Ingestion]
    B[Artist Collaboration Data] --> C
    C --> D[Schema Inspection]
    D --> E[Data Cleaning and Preprocessing]
    E --> F[NetworkX Graph Construction]
    F --> G[Graph Centrality Analysis]
    G --> H[Feature Engineering]
    H --> I[Spark DataFrame Conversion]
    I --> J[ML Feature Assembly]
    J --> K[Linear Regression]
    J --> L[K-Means Clustering]
    K --> M[Model Evaluation]
    L --> M
    M --> N[Analytical Insights]
```

## Key Features

- Batch ingestion of artist metadata and collaboration datasets using Apache Spark.
- Schema inspection, numerical data conversion, and missing value handling.
- Graph construction using artist nodes and collaboration relationships.
- Network centrality analysis using NetworkX.
- Feature engineering for downstream predictive analytics.
- Integration of graph-derived features with Spark MLlib.
- Artist popularity prediction using linear regression.
- Exploration of artist segmentation using K-Means clustering.
- Model evaluation and graph visualization.

## Data Sources

The project uses two structured source datasets.

| Dataset | Description |
|---------|-------------|
| nodes.csv | Artist identifiers, names, follower counts, and popularity attributes |
| edges.csv | Collaboration relationships between artists |

Artist identifiers establish the relationship between the metadata and graph datasets.

## Pipeline Implementation

| Processing Layer | Implementation |
|------------------|----------------|
| Data Ingestion | Apache Spark CSV readers |
| Schema Inspection | PySpark DataFrames |
| Data Preprocessing | Pandas and numerical data conversion |
| Data Quality | Missing and invalid numerical value handling |
| Graph Construction | NetworkX undirected graph |
| Graph Analytics | Network centrality algorithms |
| Feature Engineering | Graph-derived attributes and artist metadata |
| Feature Assembly | Spark MLlib VectorAssembler |
| Predictive Modeling | Linear Regression |
| Clustering | K-Means |
| Model Evaluation | RMSE, R-squared and silhouette analysis |
| Visualization | Matplotlib and NetworkX |

## Data Preprocessing

The preprocessing workflow prepares source data for graph analytics and machine learning.

- Inspect incoming dataset schemas.
- Convert follower and popularity attributes into numerical data types.
- Handle missing and invalid numerical values.
- Convert Spark DataFrames into Pandas DataFrames for NetworkX processing.
- Prepare artist identifiers and collaboration relationships for graph construction.
- Convert engineered feature datasets back into Spark DataFrames for machine learning.

## Graph Construction

The artist collaboration network is represented as an undirected graph.

- Nodes represent individual Spotify artists.
- Edges represent collaboration relationships.
- Node attributes include artist names, follower counts, and popularity.
- Selected artist subgraphs are used for centrality analysis and visualization.

NetworkX provides the graph representation and analytical capabilities required to explore relationships between artists.

## Graph Feature Engineering

Network-based features are derived to represent artist connectivity, influence, and structural importance.

| Feature | Description |
|---------|-------------|
| Degree Centrality | Measures direct connectivity within the collaboration network |
| Betweenness Centrality | Identifies artists connecting different areas of the network |
| Closeness Centrality | Measures proximity to other artists within the graph |
| Eigenvector Centrality | Evaluates connections to influential artists |
| PageRank | Estimates relative importance within the collaboration network |
| Follower Count | Represents artist audience size |

Centrality features are calculated on a selected artist subgraph and mapped back to the artist dataset.

Artists outside the selected subgraph receive default centrality values in the original implementation.

## Machine Learning Workflow

### Popularity Prediction

Spark MLlib Linear Regression is used to explore relationships between artist popularity, audience size, and graph-derived features.

The modeling workflow includes:

- Numerical feature preparation.
- Missing and infinite value removal.
- Feature vector assembly using VectorAssembler.
- Training and testing dataset separation.
- Regression model training.
- Popularity prediction.
- Model evaluation.

### Artist Clustering

K-Means clustering is explored to identify potential artist groupings based on audience characteristics and network connectivity.

The clustering workflow includes:

- Graph-derived feature preparation.
- Feature vector assembly.
- Evaluation of different cluster configurations.
- Cluster selection using silhouette analysis.

## Model Evaluation

The project incorporates regression and clustering evaluation techniques.

| Evaluation Metric | Purpose |
|-------------------|---------|
| RMSE | Measures regression prediction error |
| R-squared | Evaluates the explanatory capability of the regression model |
| Silhouette Score | Evaluates the separation and cohesion of clusters |

## Data Engineering Concepts Demonstrated

- Batch Data Ingestion
- Distributed Data Processing
- Structured Data Preprocessing
- Schema Inspection
- Data Quality
- Graph Data Modeling
- Feature Engineering
- Data Transformation
- Spark DataFrame Processing
- Machine Learning Data Preparation
- Analytical Data Workflows
- Data Engineering and Machine Learning Integration

## Repository Structure

```text
spotify-graph-analytics/
|
|-- Spotify Graph Analytics.ipynb
|-- README.md
```

## Getting Started

### Prerequisites

- Python
- Java
- Apache Spark / PySpark
- Jupyter Notebook
- Compatible artist metadata and collaboration datasets

### Clone the Repository

```bash
git clone https://github.com/kramineni0801/spotify-graph-analytics.git
cd spotify-graph-analytics
```

### Install Dependencies

```bash
python -m pip install pyspark pandas networkx matplotlib scipy notebook
```

### Configure Input Data

Place the following source datasets in the project directory:

```text
nodes.csv
edges.csv
```

Update the dataset paths inside the notebook to reference your local files.

```python
nodes_df = spark.read.csv(
    "nodes.csv",
    header=True,
    inferSchema=True
)

edges_df = spark.read.csv(
    "edges.csv",
    header=True,
    inferSchema=True
)
```

Ensure the following imports are available before executing the clustering section:

```python
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
```

### Run the Project

```bash
jupyter notebook
```

Open `Spotify Graph Analytics.ipynb` and execute the notebook cells sequentially.

## Engineering Considerations

- Spark is used for batch ingestion, structured data processing, and machine learning.
- NetworkX graph operations execute locally rather than as distributed Spark computations.
- Converting Spark DataFrames to Pandas introduces driver-memory constraints.
- Centrality calculations are performed on a selected artist subgraph to limit computational complexity.
- Reproducing the workflow requires access to compatible source datasets.

## Future Enhancements

- Distributed graph processing using GraphFrames.
- Persistent feature datasets using Parquet and Delta Lake.
- Automated schema enforcement and data quality validation.
- Incremental feature processing.
- Workflow orchestration using Apache Airflow.
- ML experiment tracking using MLflow.
- Modular and reusable pipeline components.
- Automated testing and CI/CD integration.
- Cloud-based execution using Databricks.

## Project Scope

Originally developed as an academic project and maintained as a personal portfolio implementation demonstrating graph-based data processing, feature engineering, and machine learning integration.

The project represents an exploratory analytical workflow rather than a production-deployed machine learning system.

Future enhancements represent proposed extensions.

## Author

**Keerthan Ramineni**

Data Engineer | Cloud Data Platforms | Distributed Data Processing | ML Enablement

[GitHub Profile](https://github.com/kramineni0801)
