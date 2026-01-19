# Keystroke Authentication System

A deep learning-based keystroke authentication system using Siamese Transformer architecture for user verification based on typing patterns.

## Overview

This project implements a keystroke dynamics authentication system that can verify users based on their unique typing patterns. It uses a Siamese Transformer neural network to learn and compare keystroke patterns.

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

### Training the Model

```bash
python main.py
```

### Preprocessing Data

```bash
python preprocess.py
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

The project includes keystroke session data from multiple users, stored in JSON format in the `data/sessions/` directory.

## License

[Add your license here]

## Contributors

[Add your name and contributors here]

## Acknowledgments

This project was developed as part of EDAI TY SEM1 coursework.
