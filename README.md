# SNCF Train Delay Prediction Dashboard

## Project Overview

You are part of the SNCF Data Analysis Service, dedicated to improving the efficiency of train travel across France. Your mission is to analyze historical train delay data, uncover hidden patterns, and develop a predictive model to forecast delays before they happen.

If successful, your dashboard will help thousands of travelers better plan their journeys by providing insights and delay predictions. The project involves data cleaning, exploratory analysis, predictive modeling, and dashboard development.

---

## Objectives

- **Data Cleaning & Preprocessing**: Handle missing values, fix inconsistencies, and prepare the dataset for analysis.
- **Exploratory Data Analysis (EDA)**: Generate insightful visualizations to understand trends and correlations in train delays.
- **Predictive Modeling**: Implement a basic machine learning model to predict train delays.
- **Dashboard Development**: Create an interactive web app using Streamlit to display insights and allow user interaction.

---

## Project Structure

- `dataset.csv`: Raw historical train delay data.
- `cleaned_dataset.csv`: Cleaned dataset ready for analysis and modeling.
- `tardis_eda.ipynb`: Jupyter Notebook for data cleaning and exploratory analysis.
- `tardis_model.ipynb`: Jupyter Notebook for training the predictive model (uses PyTorch).
- `model.joblib`: Saved machine learning model for delay prediction.
- `tardis_dashboard.py`: Streamlit dashboard application for data visualization and predictions.
- `requirements.txt`: List of required Python packages.
- `README.md`: Project documentation and usage guide.

---

## Installation

### 1. Install Python
Make sure you have Python 3.8 or higher installed. You can download it from [python.org](https://www.python.org/downloads/).

### 2. Install Jupyter Notebook
```bash
pip install notebook
```

### 3. Install Project Dependencies
It is recommended to use a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

---

## Usage

### 1. Data Cleaning & EDA
Open `tardis_eda.ipynb` in Jupyter Notebook to clean the data and perform exploratory analysis:
```bash
jupyter notebook tardis_eda.ipynb
```

### 2. Model Training
Open `tardis_model.ipynb` to train the predictive model:
```bash
jupyter notebook tardis_model.ipynb
```
The trained model will be saved as `model.joblib`.

### 3. Launch the Dashboard
Run the Streamlit dashboard to explore data and make predictions:
```bash
streamlit run tardis_dashboard.py
```

---

## Features
- Interactive data visualizations (maps, graphs, etc.)
- Delay prediction based on user input
- User-friendly interface for non-developers

---

## Notes
- The dashboard is designed to be accessible to all users, including non-developers.
- For any issues or questions, please refer to the comments in the code or contact the project team.