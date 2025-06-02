# Data Directory

## 📌 Purpose
This directory stores all datasets used in the project. It is organized to separate raw, processed, and output data.

## 📂 Structure
data/
├── raw/ # Unmodified source data files
├── processed/ # Cleaned and transformed datasets
├── outputs/ # Generated outputs from analyses (e.g., figures, tables)

## ⚠️ Notes

- **Raw data is not version-controlled**. Use `.gitignore` to exclude large or sensitive files.
- Always document the source of raw datasets and any cleaning logic used.
- Processed data should be reproducible from raw inputs via project code.
- Outputs may be generated during notebook runs or backtesting.

## 🧠 Audience

This folder is intended for users who are:
- Running models locally
- Replicating analyses
- Contributing to the data engineering layer of the project