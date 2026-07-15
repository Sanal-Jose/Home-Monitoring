# Agentic AI for mmWave Radar-Based Home Monitoring

An Agentic AI system that integrates **Human Activity Recognition (HAR)**, **Fall Detection**, and **Caregiver Communication** using mmWave Radar. This project processes radar signals, classifies human activities/transitions, runs a rule-based reasoning agent to assess risks, and automatically generates structured session reports.

## 🚀 Key Features
- **Deep Learning Classifier**: Temporal and CNN-based modeling of mmWave radar signals to distinguish activities (e.g., sitting down, walking, falling, stretching).
- **Agentic Reasoning (`HomeCareAgent`)**: A logic engine that processes classification semantics to calculate real-time risk scores and triggers alerts.
- **Transition Anomaly Detection**: Monitors transitions between states to identify sudden or unexpected behaviors (e.g., walking immediately followed by a fall).
- **Streamlit Dashboard**: Interactive UI visualizing model accuracy, behaviour analytics, timeline events, and automated narrative reports.

## 📂 Repository Structure
```text
├── Project_Implementation/
│   ├── app.py                # Streamlit Dashboard UI
│   ├── mmWave.ipynb          # Model Training and Evaluation Notebook
│   └── pipeline/             # Agentic AI reasoning & analytics engine
│       ├── agent.py          # HomeCareAgent logic
│       ├── risk_engine.py    # Risk Assessment engine
│       ├── alert_engine.py   # Caregiver Alert generator
│       ├── semantic_mapper.py# Label-to-semantic mapper
│       └── transition_analyzer.py # Computes transition probabilities
└── README.md
```

## 🛠️ Getting Started

### Prerequisites
- Python 3.8+
- PyTorch
- Streamlit

### Installation
1. Clone the repository:
   ```bash
   git clone <your-repository-url>
   cd mmwave-home-monitoring
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Run the Streamlit Dashboard:
   ```bash
   cd Project_Implementation
   streamlit run app.py
   ```

## 📊 Dataset Setup & Structure

The models are trained and evaluated using the **RADHOME (Radar-based Human Activity Dataset in Home Environments)** dataset, which contains mmWave radar spectrograms for activity transitions.

### 1. Download the Dataset
You can download the dataset from Mendeley Data or Kaggle:
*   **Mendeley Data Link**: [RADHOME Dataset (DOI: 10.17632/8dgmsnp9ph.2)](https://doi.org/10.17632/8dgmsnp9ph.2)
*   **Kaggle Datasets**: Search for `RADHOME` or use the Kaggle CLI:
    ```bash
    kaggle datasets download -d <username>/radhome-dataset
    ```

### 2. Extract and Place the Files
Extract the downloaded zip file and place the processed `RadHar` folder inside the `Project_Implementation/` directory.

The folder structure should look like this:
```text
Project_Implementation/
└── RadHar/
    ├── Falling to waving for help/
    ├── Sitting down to drinking water/
    ├── Sitting down to stretching/
    ├── Sitting down to walking/
    ├── Walking to falling/
    └── Walking to picking up things/
```

