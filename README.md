# 🏡 House Price Prediction — Ames Housing Dataset

**An End-to-End Machine Learning Project | Developed by @uchecyril**

An end-to-end machine learning project that predicts residential house prices using property characteristics from the Ames Housing dataset.

The project covers the complete machine learning workflow, from exploratory data analysis and data preprocessing to model development, evaluation, model persistence, and deployment through an interactive Streamlit application.

The application allows users to upload property datasets, generate house-price predictions, review prediction results, and download the results as CSV files.

---

## 📌 Project Overview

The objective of this project is to develop a machine learning model capable of estimating residential property prices based on features such as:

- Overall house quality and condition.
- Living area and lot size.
- Number of bedrooms and bathrooms.
- Garage and basement characteristics.
- Neighbourhood and location.
- Construction year and other property features.

The trained model learns relationships between these characteristics and historical house sale prices.

A Streamlit web application was developed to make the trained model accessible through a simple user interface. Users can upload a CSV dataset, generate predictions, view summary statistics, and download the predicted prices.

## 🎯 Project Objectives

- Explore and understand a real-world housing dataset.
- Identify important features and relationships affecting house prices.
- Handle missing values and prepare data for machine learning.
- Build and compare multiple regression models.
- Evaluate model performance using appropriate regression metrics.
- Save the best-performing model and preprocessing pipeline.
- Develop an interactive Streamlit application.
- Generate predictions for previously unseen property records.
- Document and organise the project for reproducibility and future development.

## 📂 Dataset

**Dataset:** Ames Housing Dataset

**Source:** Kaggle — House Prices: Advanced Regression Techniques.

**Dataset location:** Ames, Iowa, USA.

The dataset contains information about residential properties, including their physical characteristics, quality, condition, location, and sale prices.

| Dataset | Records | Columns |
|---|---:|---:|
| Training data | 1,460 | 81 |
| Test data | 1,459 | 80 |

The training dataset contains the target variable, `SalePrice`, while the test dataset does not.

The original CSV files were preserved without modification.

The training dataset was used for model development and evaluation, while the test dataset was used to generate predictions for previously unseen properties.

## 🔍 Exploratory Data Analysis (EDA)

Exploratory Data Analysis was performed to understand the dataset before model development.

Key activities included:

- Dataset structure and statistical summaries.
- Numerical and categorical feature analysis.
- Missing-value investigation.
- Sale price distribution analysis.
- Correlation analysis.
- Relationship between house quality and sale price.
- Relationship between living area and sale price.
- Neighbourhood-based price comparisons.
- Outlier investigation.

Some of the strongest observed correlations with `SalePrice` included:

| Feature | Correlation |
|---|---:|
| OverallQual | 0.791 |
| GrLivArea | 0.709 |
| GarageCars | 0.640 |
| GarageArea | 0.623 |
| TotalBsmtSF | 0.614 |

These findings helped establish an understanding of the characteristics associated with residential property prices.

## 🧹 Data Cleaning and Preprocessing

The preprocessing workflow included:

1. Separating independent features (`X`) from the target (`y`).
2. Identifying numerical and categorical features.
3. Investigating and handling missing values.
4. Applying median imputation to selected numerical features.
5. Representing confirmed property absences, such as no garage or basement, using appropriate categories.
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

The preprocessing transformations were fitted on the training portion only to prevent data leakage.

## 🤖 Model Development

Three regression algorithms were trained and evaluated:

1. Random Forest Regressor.
2. Extra Trees Regressor.
3. Gradient Boosting Regressor.

### Model Evaluation Results

The models were evaluated using:

- Mean Absolute Error (MAE).
- Root Mean Squared Error (RMSE).
- R² Score.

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

The complete preprocessing and prediction pipeline was saved using Joblib.

This allows the application to process new property records and generate predictions without retraining the model every time a user makes a prediction.

## 🌐 Streamlit Web Application

An interactive web application was developed using Streamlit.

The application provides a user-friendly interface for uploading housing datasets and generating predictions using the trained Gradient Boosting model.

### Application Features

- CSV dataset upload.
- Uploaded dataset preview.
- Automated house-price prediction.
- Prediction summary statistics.
- Average, highest, and lowest predicted house prices.
- Prediction results table.
- Downloadable prediction CSV file.
- Responsive, professionally styled user interface.

### Application Screenshots

**1. Application Homepage**

![House Price Predictor Application](results/screenshots/app_homepage.png)

**2. Uploaded Dataset Preview**

![Uploaded Dataset Preview](results/screenshots/dataset_upload.png)

**3. Prediction Results**

![House Price Prediction Results](results/screenshots/prediction_results.png)

### How to Use the House Price Prediction Application

The application is designed to accept CSV files containing property information in the required Ames Housing feature format.

Follow these steps to generate house-price predictions:

**Step 1: Open the application**

Launch the application in your web browser.

**Step 2: Prepare your property dataset**

Prepare a CSV file containing the required property features.

The file should follow the same feature structure and definitions used during model training.

**Step 3: Upload your CSV file**

Under **Upload Your House Dataset**, click **Browse files** and select your CSV file.

You can also drag and drop the file into the upload area.

**Step 4: Review the uploaded dataset**

After uploading, the application displays a preview of the dataset and indicates how many property records were detected.

Check that the uploaded data is correct before proceeding.

**Step 5: Generate predictions**

Navigate to the **Generate Predictions** section and click:

**Predict House Prices**

The application will process the uploaded records and generate estimated sale prices using the saved machine learning pipeline.

**Step 6: Review the prediction results**

Review the generated results, including the predicted prices and available summary statistics.

The application provides information such as:

- Average predicted house price.
- Highest predicted house price.
- Lowest predicted house price.
- Individual predicted prices for uploaded property records.

**Step 7: Download your predictions**

Download the generated prediction results as a CSV file for further analysis or record keeping.

The prediction output includes the property identifier and its predicted sale price.

**Important:** The application uses an already-trained model. Uploading a dataset and generating predictions does not retrain the model.

## 📋 Input Data Requirements

The trained model expects **79 predictor features** from the Ames Housing dataset:

- 36 numerical features.
- 43 categorical features.

The application automatically retrieves the expected feature names from the saved model and checks uploaded CSV files to ensure that all required columns are present.

### Required Input Format

- The CSV must contain all 79 required predictor columns.
- Column names must match the original Ames Housing feature names.
- Numerical and categorical values must follow the expected feature definitions and measurement units.
- The `Id` column is optional. If provided, it is retained to identify individual prediction results.
- The `SalePrice` column is not required because it is the value the model predicts.
- Additional columns that are not required by the model are ignored.
- Some missing cell values can be handled automatically by the saved preprocessing pipeline.

The application automatically arranges the required features in the correct order before generating predictions.

### Suitable Data Sources

Suitable input data may come from:

1. The original Kaggle Ames Housing test dataset.
2. Other property records from Ames, Iowa, provided they follow the same feature definitions.
3. Custom property datasets accurately converted into the required 79-feature format.

A simple property listing containing only an address, number of bedrooms, bathrooms, and asking price is insufficient.

**Important:** Although the application can technically generate predictions for compatible datasets from other geographical locations, the model was trained using historical housing data from Ames, Iowa, USA. Predictions for other housing markets have not been independently validated and should be treated as experimental estimates.

### Examples of Required Property Features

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

These values are illustrative examples, not a complete input file.

For the full list of features, their definitions, and accepted categories, refer to the original `data_description.txt` file supplied with the Ames Housing dataset.

### Where Should Input Data Come From?

Suitable input data can come from:

1. **The original Kaggle Ames Housing test dataset:** This is the most straightforward way to test the application because it already follows the expected feature structure.

2. **Property records from the Ames Housing market:** Other property records may be used if their information can be accurately mapped to the 79 required features.

3. **Custom property datasets:** A custom dataset can be prepared from property surveys, records, or other sources, provided that all required features are represented using the correct definitions and measurement units.

**Important input requirement:** A simple property listing containing only an address, number of bedrooms, number of bathrooms, and asking price is not sufficient. The current model requires the complete set of 79 predictor features in the expected format.

Missing values may be handled by the saved preprocessing pipeline, but missing information should not be confused with information that has never been collected or cannot be reliably established.

## 🌍 Model Scope and Limitations

This is an important consideration when interpreting the predictions.

The model was trained using historical residential property data from **Ames, Iowa, USA**.

It learned relationships between property characteristics and sale prices within that particular housing market.

Although the application can technically generate predictions for unfamiliar property records when they follow the expected input structure, this does not mean that the predictions will be accurate in every location.

### What Types of Properties Can the Model Predict?

| Property location or input | Expected suitability |
|---|---|
| Properties represented in the Ames dataset | Most appropriate use |
| Other properties in Ames with compatible features | Reasonable estimates, subject to model limitations |
| Properties elsewhere in Iowa | Uncertain; not independently validated |
| Properties in New York or California | Not reliably validated |
| Properties in Austria | Not reliably validated |
| Properties in Nigeria | Not reliably validated |

The model has not been trained or validated on housing markets outside Ames, Iowa.

Differences in construction practices, property values, land prices, economic conditions, currencies, neighbourhood characteristics, and local market behaviour can significantly affect prediction accuracy.

Therefore:

- Predictions should be treated as estimates, not guaranteed market values.
- The model should not be used as a professional property valuation service.
- Predictions for properties outside the original market should be treated as experimental.
- The validation metrics do not guarantee accuracy for every unseen property.

To develop a reliable house-price prediction model for another country or housing market, representative local property sales data would be required. The model would then need to be retrained and evaluated using that market's data.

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

## 📁 Project Structure

```text
02-House-Price-Prediction/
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
├── src/
│
├── .gitignore
├── README.md
└── requirements.txt
```

The original dataset files and processed data are excluded from GitHub through `.gitignore`. They must be obtained or generated separately when reproducing the complete workflow.

## ⚙️ Installation and Setup

### Prerequisites

- Python installed.
- Git installed.
- Internet connection for downloading dependencies.

### 1. Clone the repository

```bash
git clone https://https://github.com/uchecyril500/02-House-Price-Prediction.git
```

### 2. Navigate into the project directory

```bash
cd 02-House-Price-Prediction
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

Ensure that the trained model file is available inside:

```text
models/house_price_model.pkl
```

The application requires this saved model pipeline to generate predictions.

The original Kaggle training and test datasets are required for reproducing the complete data analysis and model development workflow. They are not required for ordinary application use if the trained model file is already available.

### 7. Launch the Streamlit application

From the project root directory, run:

```bash
python -m streamlit run app/app.py
```

The application will be available locally at:

```text
http://localhost:8501
```

Open the address in your web browser to access the House Price Predictor.

## 📊 Prediction Output

The final model generated predictions for all 1,459 records in the Kaggle test dataset.

The Kaggle submission file was created with the required columns:

- `Id`
- `SalePrice`

The application was also tested locally using the original test dataset.

Prediction generation and CSV downloading were successfully verified.

The application can process multiple compatible property records in one uploaded CSV file.

## 🚀 Future Improvements

Potential improvements include:

- Hyperparameter optimization.
- Additional feature engineering.
- Further model comparisons.
- Improved model explainability using feature importance and SHAP.
- Public deployment of the Streamlit application.
- Enhanced property-level prediction interfaces.
- Additional input validation and user guidance.
- Training and evaluating models on property datasets from other geographical markets.
- Developing a more general property valuation system using representative data from multiple regions.

## ⚠️ Limitations

- The model was developed using historical housing data from Ames, Iowa.
- The model has not been validated for other countries or housing markets.
- Predictions depend on the quality, completeness, and compatibility of uploaded property data.
- The validation metrics represent performance on a held-out portion of the available training dataset, not a guarantee of performance on every unseen property.
- The model estimates sale prices based on patterns learned from historical data. It does not automatically account for current market changes, inflation, interest rates, or other external economic factors.

The application should therefore be considered a machine learning demonstration and estimation tool rather than a replacement for a professional property valuation.

## 👨‍💻 Author

**@uchecyril**

Mechanical Engineering Background | BSc Artificial Intelligence Student | Aspiring AI Engineer

Interested in Machine Learning, Artificial Intelligence, Data Science, and practical AI engineering applications.

---

*Built with Python, Scikit-learn, and Streamlit.*
