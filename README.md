# 🏡 House Price Prediction — Ames Housing Dataset

**An End-to-End Machine Learning Project | Developed by @uchecyril**

An end-to-end machine learning project that predicts residential house prices using property characteristics from the Ames Housing Dataset.

This project demonstrates the complete machine learning workflow, including exploratory data analysis, data preprocessing, model development, evaluation, model persistence, and deployment through an interactive Streamlit application.

The application allows users to upload compatible property datasets, generate house-price predictions, review prediction summaries, and download the results as CSV files.

---

## 📌 Project Overview

The objective of this project is to develop a machine learning model capable of estimating residential property prices based on features such as:

- Overall house quality and condition.
- Living area and lot size.
- Number of bedrooms and bathrooms.
- Garage and basement characteristics.
- Neighbourhood and location.
- Construction year and other property features.

A Streamlit web application was developed to make the trained model accessible through a simple user interface.

## 🎯 Project Objectives

- Explore and understand a real-world housing dataset.
- Identify important features and relationships affecting house prices.
- Handle missing values and prepare data for machine learning.
- Build and compare multiple regression models.
- Evaluate model performance using regression metrics.
- Save the best-performing model and preprocessing pipeline.
- Develop an interactive Streamlit application.
- Generate predictions for previously unseen property records.
- Publish and document the project on GitHub.

## 📂 Dataset

**Dataset:** Ames Housing Dataset  
**Source:** Kaggle — House Prices: Advanced Regression Techniques  
**Location represented:** Ames, Iowa, USA

| Dataset | Records | Columns |
|---|---:|---:|
| Training data | 1,460 | 81 |
| Test data | 1,459 | 80 |

The training dataset contains the target variable `SalePrice`, while the test dataset does not.

The original CSV files were preserved without modification.

## 🔍 Exploratory Data Analysis (EDA)

Exploratory Data Analysis was performed to understand the dataset before model development.

Activities included:

- Dataset structure and statistical summaries.
- Numerical and categorical feature analysis.
- Missing-value investigation.
- Sale-price distribution analysis.
- Correlation analysis.
- House quality and sale-price relationships.
- Living area and sale-price relationships.
- Neighbourhood-based price comparisons.
- Outlier investigation.

Some of the strongest observed correlations with `SalePrice` were:

| Feature | Correlation |
|---|---:|
| OverallQual | 0.791 |
| GrLivArea | 0.709 |
| GarageCars | 0.640 |
| GarageArea | 0.623 |
| TotalBsmtSF | 0.614 |

These findings helped establish an understanding of the property characteristics associated with sale prices.

## 🧹 Data Cleaning and Preprocessing

The preprocessing workflow included:

1. Separating independent features (`X`) from the target (`y`).
2. Identifying numerical and categorical features.
3. Investigating and handling missing values.
4. Applying median imputation to selected numerical features.
5. Representing confirmed property absences using appropriate categories.
6. Removing the `Id` column from model inputs while preserving identifiers for prediction output.
7. Building an automated Scikit-learn preprocessing pipeline.
8. Applying One-Hot Encoding to categorical features.
9. Splitting labelled data into training and validation sets.

**Final feature preparation:**

- 36 numerical features.
- 43 categorical features.
- 79 original model features.
- 301 transformed features after One-Hot Encoding.

An 80/20 training-validation split was used:

- Training: 1,168 properties.
- Validation: 292 properties.

Preprocessing transformations were fitted on the training portion only to prevent data leakage.

## 🤖 Model Development and Evaluation

Three regression algorithms were trained and evaluated:

1. Random Forest Regressor.
2. Extra Trees Regressor.
3. Gradient Boosting Regressor.

The models were evaluated using:

- Mean Absolute Error (MAE).
- Root Mean Squared Error (RMSE).
- R² Score.

### Model Evaluation Results

| Model | MAE | RMSE | R² Score |
|---|---:|---:|---:|
| Gradient Boosting | $16,899.68 | $27,076.01 | 0.9044 |
| Extra Trees | $17,631.31 | $28,224.53 | 0.8961 |
| Random Forest | $17,591.10 | $28,951.40 | 0.8907 |

### Selected Model: Gradient Boosting Regressor

Gradient Boosting achieved the strongest validation performance among the three models.

**Validation performance:**

- MAE: $16,899.68
- RMSE: $27,076.01
- R² Score: 0.9044

The selected model was subsequently retrained using all 1,460 labelled training records.

The complete preprocessing and prediction pipeline was saved using Joblib as:

`models/house_price_model.pkl`

This allows the application to process new property records without retraining the model for every prediction request.

## 🌐 Streamlit Web Application

An interactive web application was developed using Streamlit.

### Application Features

- CSV dataset upload.
- Uploaded dataset preview.
- Automated house-price prediction.
- Prediction summary statistics.
- Average, highest, and lowest predicted prices.
- Prediction results table.
- Downloadable prediction CSV file.
- Professionally styled user interface.

### Application Screenshots

**1. Application Homepage**

![House Price Predictor Application](results/screenshots/app_homepage.png)

**2. Uploaded Dataset Preview**

![Uploaded Dataset Preview](results/screenshots/dataset_upload.png)

**3. Prediction Results**

![House Price Prediction Results](results/screenshots/prediction_results.png)

## 🚀 Using the Application

1. Open the deployed application or launch it locally.
2. Prepare a CSV file containing the required Ames Housing property features.
3. Under **Upload Your House Dataset**, click **Browse files** or drag and drop the CSV file.
4. Review the uploaded dataset preview.
5. Click **Predict House Prices**.
6. Review the generated predictions and summary statistics.
7. Download the prediction results as a CSV file.

The application uses an already-trained model. Uploading a dataset does not retrain the model.

## 📋 Input Data Requirements

The trained model expects **79 predictor features**:

- 36 numerical features.
- 43 categorical features.

The application checks uploaded CSV files against the expected feature names retrieved from the saved model.

### Required Input Format

- The CSV must contain all 79 required predictor columns.
- Column names must match the original Ames Housing feature names.
- Numerical and categorical values must follow the expected feature definitions and measurement units.
- The `Id` column is optional. If provided, it is retained to identify individual prediction results.
- The `SalePrice` column is not required.
- Additional columns that are not required by the model are ignored.
- Some missing cell values can be handled by the saved preprocessing pipeline.

The application automatically arranges the required features in the correct order before generating predictions.

### Examples of Required Features

| Feature | Description | Example |
|---|---|---:|
| OverallQual | Overall material and finish quality | 7 |
| YearBuilt | Original construction year | 2005 |
| GrLivArea | Above-ground living area in square feet | 1800 |
| FullBath | Number of full bathrooms above grade | 2 |
| BedroomAbvGr | Number of bedrooms above grade | 3 |
| GarageCars | Garage capacity in cars | 2 |
| LotArea | Lot size in square feet | 9000 |
| Neighborhood | Physical location within Ames | CollgCr |

These are illustrative examples, not a complete input file.

For the full feature definitions and accepted categories, refer to the original `data_description.txt` supplied with the Kaggle dataset.

**Important:** A simple property listing containing only an address, number of bedrooms, bathrooms, and asking price is insufficient. The current model requires the complete set of 79 predictor features.

## 🌍 Model Scope and Limitations

The model was trained using historical residential property data from **Ames, Iowa, USA**.

It learned relationships between property characteristics and sale prices within that particular housing market.

Although the application can technically generate predictions for compatible property records from other locations, this does not mean those predictions will be accurate.

| Property location | Expected suitability |
|---|---|
| Properties represented in the Ames dataset | Most appropriate use |
| Other properties in Ames with compatible features | Reasonable estimates, subject to limitations |
| Other locations in Iowa | Uncertain; not independently validated |
| New York or California | Not reliably validated |
| Austria | Not reliably validated |
| Nigeria | Not reliably validated |

Differences in construction practices, property values, land prices, economic conditions, currencies, neighbourhood characteristics, and local market behaviour can significantly affect prediction accuracy.

Therefore:

- Predictions are estimates, not guaranteed market values.
- The application is not a professional property valuation service.
- Predictions outside Ames should be treated as experimental.
- Validation metrics do not guarantee accuracy for every unseen property.
- The model does not automatically account for current market changes, inflation, interest rates, or other external economic factors.

A reliable model for another country or housing market would require representative local property sales data, followed by retraining and evaluation.

## 🛠️ Technologies and Tools

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine learning and preprocessing |
| Joblib | Model persistence |
| Streamlit | Interactive web application |
| Jupyter Notebook | Data analysis and experimentation |
| VS Code | Development environment |
| Git and GitHub | Version control and project hosting |
| Render | Cloud application hosting |

## 📁 Project Structure

```text
House-Price-Prediction/
│
├── app/
│   └── app.py
│
├── data/
│   ├── raw/                  # Original datasets (not committed)
│   └── processed/            # Processed data (not committed)
│
├── models/
│   └── house_price_model.pkl
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   └── 02_data_preprocessing.ipynb
│
├── results/
│   ├── submission.csv
│   └── screenshots/
│       ├── app_homepage.png
│       ├── dataset_upload.png
│       └── prediction_results.png
│
├── .gitignore
├── README.md
└── requirements.txt
```

The original dataset files and processed data are excluded from GitHub through `.gitignore`. They must be obtained or generated separately when reproducing the complete workflow.

## ⚙️ Installation and Local Setup

### Prerequisites

- Python installed.
- Git installed.
- Internet connection for downloading dependencies.

### 1. Clone the repository

```bash
git clone https://github.com/uchecyril500/House-Price-Prediction.git
```

### 2. Navigate into the project directory

```bash
cd House-Price-Prediction
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the virtual environment

**Windows PowerShell:**

```powershell
.venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
python -m pip install -r requirements.txt
```

The project uses pinned dependency versions to help maintain compatibility with the saved machine learning model.

### 6. Check the trained model

Ensure that this file exists:

```text
models/house_price_model.pkl
```

The application requires the saved model pipeline to generate predictions.

The original Kaggle datasets are needed to reproduce the complete data analysis and model development workflow. They are not required for ordinary application use if the trained model file is available.

### 7. Launch the Streamlit application

From the project root directory, run:

```bash
python -m streamlit run app/app.py
```

Open the following address in your browser:

```text
http://localhost:8501
```

## ☁️ Deployment on Render

The application is deployed as a Python Web Service on Render.

### Live Application

**Public application URL:** https://house-price-prediction-3voy.onrender.com

[Click here to open the live House Price Predictor application](https://house-price-prediction-3voy.onrender.com)

### Deployment Configuration

| Setting | Value |
|---|---|
| Repository | `uchecyril500/House-Price-Prediction` |
| Branch | `main` |
| Runtime | Python 3 |
| Root Directory | Leave blank |
| Build Command | `pip install -r requirements.txt` |
| Start Command | `streamlit run app/app.py --server.address 0.0.0.0 --server.port $PORT` |

The deployment uses the saved model file committed to the GitHub repository.

The free Render instance may spin down after inactivity, which can cause a delay when the application is opened again.

## 📊 Prediction Output

The final model generated predictions for all 1,459 records in the Kaggle test dataset.

The Kaggle submission file was created with:

- `Id`
- `SalePrice`

The Streamlit application was tested locally using the original test dataset.

Prediction generation and CSV downloading were successfully verified.

The application can process multiple compatible property records in one uploaded CSV file.

## 🚀 Future Improvements

Potential improvements include:

- Hyperparameter optimization.
- Additional feature engineering.
- Further model comparisons.
- Improved model explainability using feature importance and SHAP.
- Enhanced property-level prediction interfaces.
- Additional input validation and user guidance.
- Training and evaluating models on property datasets from other geographical markets.
- Developing a more general property valuation system using representative data from multiple regions.

## ⚠️ Limitations

- The model was developed using historical housing data from Ames, Iowa.
- The model has not been validated for other countries or housing markets.
- Predictions depend on the quality, completeness, and compatibility of uploaded property data.
- Validation metrics represent performance on a held-out portion of the training dataset, not a guarantee of performance on every unseen property.
- The model does not automatically account for current market changes or external economic factors.

The application should therefore be considered a machine learning demonstration and estimation tool rather than a replacement for professional property valuation.

## 👨‍💻 Author

**@uchecyril**

Mechanical Engineering Background | BSc Artificial Intelligence Student | Aspiring AI Engineer

Interested in Machine Learning, Artificial Intelligence, Data Science, and practical AI engineering applications.

---

*Built with Python, Scikit-learn, and Streamlit.*