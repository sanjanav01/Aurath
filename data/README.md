# Data Directory

This directory contains research papers and datasets used by the RAG (Retrieval Augmented Generation) system.

## Current Files

### Research Papers (PDFs)
- `41746_2020_Article_269.pdf` - Research paper on menstrual health
- `jmir-2023-1-e42164.pdf` - JMIR research paper

These PDFs are automatically parsed and indexed by the RAG system when the application starts.

## mcPHASES Dataset

The mcPHASES dataset should be placed in a subdirectory called `mcphases/` within this folder.

### Download Instructions

1. Visit: https://www.physionet.org/content/mcphases/1.0.0/
2. Sign in to PhysioNet (registration required)
3. Sign the data use agreement
4. Download the dataset
5. Extract it to: `data/mcphases/`

### Expected Structure

```
data/
├── mcphases/
│   ├── demographic.csv
│   ├── self_report_hormone.csv
│   ├── glucose.csv
│   ├── fitbit_heart_rate.csv
│   ├── fitbit_sleep.csv
│   ├── fitbit_temperature.csv
│   └── ... (other Fitbit and data tables)
├── 41746_2020_Article_269.pdf
└── jmir-2023-1-e42164.pdf
```

### Dataset Information

**mcPHASES** (menstrual cycle Physiological, Hormonal, and Self-Reported Events and Symptoms) is a comprehensive dataset for menstrual health research:

- **Participants**: 42 Canadian young adult menstruators
- **Duration**: Two 3-month data collection periods
- **Data Types**:
  - Physiological signals (Fitbit Sense smartwatches)
  - Hormonal data (Mira Plus Starter Kits: LH, E3G, PdG)
  - Continuous glucose monitoring (Dexcom G6)
  - Self-reported symptoms and events
- **Total Tables**: 23 structured tables

Reference: Lin, B., Li, J. Y., Kalani, K., Truong, K., & Mariakakis, A. (2025). mcPHASES: A Dataset of Physiological, Hormonal, and Self-reported Events and Symptoms for Menstrual Health Tracking with Wearables (version 1.0.0). PhysioNet. https://doi.org/10.13026/zx6a-2c81

## Usage

The RAG system automatically:
1. Loads and parses all PDF files in this directory
2. Extracts text and creates searchable chunks
3. Generates embeddings for semantic search (if OpenAI API key is set)
4. Loads mcPHASES dataset insights when available
5. Retrieves relevant context for user queries

No manual setup required - just place files in the correct locations and the system will handle the rest!


