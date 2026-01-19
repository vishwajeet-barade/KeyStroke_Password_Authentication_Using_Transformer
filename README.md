# Keystroke Authentication System

A deep learning-based keystroke authentication system using Siamese Transformer architecture for user verification based on typing patterns.

## Overview

This project implements a keystroke dynamics authentication system that can verify users based on their unique typing patterns. It uses a Siamese Transformer neural network to learn and compare keystroke patterns.

<img width="1113" height="945" alt="Screenshot 2026-01-19 194225" src="https://github.com/user-attachments/assets/fa402dd4-f7b9-45d6-b490-d1d4a710c44c" />

<img width="1124" height="945" alt="Screenshot 2026-01-19 194245" src="https://github.com/user-attachments/assets/96dc7fd3-a833-42b2-b11e-59da65e2e367" />


## Features

- **Siamese Transformer Architecture**: Advanced neural network for learning keystroke patterns
- **User Authentication**: Verify users based on their typing behavior
- **Session-based Analysis**: Analyzes typing patterns across multiple sessions
- **Model Checkpoints**: Pre-trained models for quick deployment

## Project Structure

```
keystroke_auth/
├── data/                          # Keystroke session data
│   └── sessions/                  # User session JSON files
├── checkpoints/                   # Trained model checkpoints
├── keystroke_siamese_transformer.py  # Siamese Transformer model architecture
├── main.py                        # Main training and evaluation script
├── preprocess.py                  # Data preprocessing utilities
├── convert_checkpoint.py          # Checkpoint conversion utilities
├── requirements.txt               # Python dependencies
└── README.md                      # This file
```

## Installation

1. Clone the repository:
```bash
git clone <your-repo-url>
cd keystroke_auth
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage


### Preprocessing Data

```bash
python preprocess.py
```

### Training the Model

```bash
python keystroke_siamese_transformer.py
```

### Convert Checkpoints 

```bash
python convert_checkpoint.py
```

### Run Twinker_Gui

```bash
python main.py
```

## Requirements

- Python 3.7+
- PyTorch
- NumPy
- Other dependencies listed in `requirements.txt`

## Model Architecture

The system uses a Siamese Transformer network that:
- Processes keystroke timing features
- Learns unique typing patterns for each user
- Compares typing samples to verify user identity

## Dataset

Raw Dataset: https://figshare.com/articles/dataset/Public_Keystroke_Dynamics_Integration_Dataset/14066456

The project includes keystroke session data from multiple users, stored in JSON format in the `data/sessions/` directory.


