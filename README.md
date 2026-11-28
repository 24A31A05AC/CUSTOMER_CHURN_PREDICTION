# ChurnIQ – Customer Churn Intelligence Platform

###DEPLOYMENT 
Applications

1. Generalized Customer Churn Prediction
   
This application is developed using Streamlit and Machine Learning. It allows users to upload different datasets and perform customer churn predictions based on the uploaded data.
Features:
- Supports different datasets.
- Performs data processing and prediction.
- Provides an interactive user interface.
- Displays prediction results.

Live Demo: https://customerchurnprediction-evb34vvvh9tmt4c2ygoagr.streamlit.app/

2. Customer Churn Prediction – Example Application

This application demonstrates customer churn prediction using a specific dataset. It explains how customer data is processed and how the machine learning model predicts whether a customer is likely to churn.
Features:
- Uses a specific customer dataset.
- Demonstrates the prediction process.
- Displays customer churn prediction results.
- Provides an interactive Streamlit interface.

Live Demo: https://customerchurnprediction-hwzzf9xxgcus6dncv9jxgm.streamlit.app/

## 1. Project Overview

ChurnIQ is a machine learning project designed to analyze customer churn, train and evaluate machine learning models, and generate predictions and visualizations.

The project contains two separate Streamlit applications:

### Application 1: Telecom Churn Prediction(example application)
- File: `app.py`
- Designed specifically for the telecom churn dataset.
- Uses the trained telecom churn model and its associated artifacts.
- Provides telecom customer churn predictions and analysis.

### Application 2: Universal Dataset Analysis(supports various datasets)
- File: `app (1).py`
- Designed to support different uploaded datasets.
- Analyzes the uploaded dataset and generates predictions and churn-related analysis according to the implemented functionality.
- Supports the universal dataset workflow rather than being restricted to the original telecom dataset.

## 2. Project Structure

```text
ChurnIQ/
│
├── step2_preprocessing.py
├── step3_eda.py
├── step4_model_training.py
├── step5_model_evaluation.py
├── step6_model_improvement.py
├── step7_novelty_implementation.py
│
├── app.py
├── app (1).py
│
├── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── archive.zip
│
├── requirements.txt
└── README.md
```

Additional model files, processed datasets, reports, and visualizations may be generated during execution.

Keep all required files in the locations expected by the Python scripts.

## 3. Software Requirements

- Python 3.10 or a compatible version
- Visual Studio Code
- Git and GitHub
- Streamlit
- Required machine learning and data analysis libraries

## 4. Initial Setup

Open the project folder in Visual Studio Code.

Open the terminal using:

Terminal → New Terminal

Create a virtual environment:

```powershell
python -m venv .venv
```

Activate the environment:

```powershell
.venv\Scripts\activate
```

Install the required dependencies:

```powershell
pip install -r requirements.txt
```

## 5. Complete Model Execution Workflow

Execute the following Python scripts in the specified order.

### Step 1: Data Preprocessing

```powershell
python step2_preprocessing.py
```

Prepares the dataset for analysis and machine learning.

### Step 2: Exploratory Data Analysis

```powershell
python step3_eda.py
```

Analyzes the dataset and generates exploratory data analysis outputs.

### Step 3: Model Training

```powershell
python step4_model_training.py
```

Trains the machine learning models implemented in the training script.

### Step 4: Model Evaluation

```powershell
python step5_model_evaluation.py
```

Evaluates the trained models using the implemented evaluation metrics.

### Step 5: Model Improvement

```powershell
python step6_model_improvement.py
```

Runs the model improvement procedures implemented in the project.

### Step 6: Novelty Implementation

```powershell
python step7_novelty_implementation.py
```

Executes the additional implementation and analysis included in the project.

After each step, wait for successful completion before moving to the next step.

Keep the generated model files, reports, and processed datasets.

## 6. Execution of app.py – Telecom Churn Prediction

The telecom application uses the trained telecom churn model and its required artifacts.

Run the application:

```powershell
streamlit run app.py
```

Open the local URL displayed in the terminal.

The application provides telecom-specific churn prediction and analysis.

This application is intended for the telecom churn dataset and is separate from the universal dataset application.

## 7. Execution of app (1).py – Universal Dataset Analysis

The universal application allows users to upload supported datasets and perform analysis and predictions.

Run the application:

```powershell
streamlit run "app (1).py"
```

Open the local URL displayed in the terminal.

Upload the required dataset using the application's upload option.

The application processes the uploaded dataset and displays the analysis and predictions supported by its implementation.

The available predictions depend on the dataset structure, target column, and functionality implemented in the application.

## 8. Running the Applications Again

After the initial setup and required model preparation, the applications can be started separately.

### Telecom application

```powershell
.venv\Scripts\activate
streamlit run app.py
```

### Universal dataset application

```powershell
.venv\Scripts\activate
streamlit run "app (1).py"
```

Press `Ctrl + C` in the terminal to stop a running Streamlit application.

## 9. Complete Execution Commands

```powershell
# Activate environment
.venv\Scripts\activate

# Preprocessing
python step2_preprocessing.py

# Exploratory Data Analysis
python step3_eda.py

# Model Training
python step4_model_training.py

# Model Evaluation
python step5_model_evaluation.py

# Model Improvement
python step6_model_improvement.py

# Novelty Implementation
python step7_novelty_implementation.py

# Telecom Churn Application
streamlit run app.py

# Universal Dataset Application
streamlit run "app (1).py"
```

## 10. Important Notes

- Run the Python scripts in the specified order.
- Ensure the required input files are available before executing each script.
- Keep the generated model files and reports required by the applications.
- The telecom application and universal application are separate.
- The telecom application is intended for the telecom churn dataset.
- The universal application is intended for supported uploaded datasets.
- Do not upload passwords, API keys, or other private credentials to GitHub.

## Conclusion

ChurnIQ provides a complete workflow from data preprocessing and exploratory data analysis to model training, evaluation, improvement, and prediction.

The project includes a dedicated telecom churn prediction application and a separate universal dataset analysis application.

Both applications can be executed independently after the required setup and model preparation.
