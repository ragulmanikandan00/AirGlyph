# AirDraw – Alphabet Recognition

## Overview

AirDraw is a real-time alphabet recognition application that allows users to draw English letters in the air using hand gestures captured through a webcam.

The application uses MediaPipe for hand tracking and a Convolutional Neural Network (CNN) built with TensorFlow to recognize handwritten uppercase and lowercase English letters.

## Features

- Real-time hand tracking using MediaPipe.
- Finger-based air drawing through webcam input.
- Recognition of uppercase and lowercase English alphabets.
- CNN-based image classification.
- Prediction confidence checking.
- Interactive drawing canvas with clear and quit controls.

## Technologies Used

- Python
- TensorFlow / Keras
- OpenCV
- MediaPipe
- NumPy
- EMNIST ByClass Dataset

## Project Structure

```text
AirDraw_Alphabet_Recognition/
├── data/
├── models/
│   └── emnist_letters_52.keras
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

1. Clone the repository.

2. Create a virtual environment:

```bash
python -m venv .venv
```

3. Activate it on Windows:

```powershell
.venv\Scripts\activate
```

4. Install dependencies:

```bash
pip install -r requirements.txt
```

## Running the Application

Connect a webcam and execute:

```bash
python main.py
```

Raise your index finger and fold the remaining fingers to draw letters in the designated webcam area.

## Keyboard Controls

| Key | Function |
|---|---|
| P | Predict the drawn letter |
| C | Clear the canvas |
| Q | Quit the application |

## Dataset

The project uses the EMNIST ByClass dataset, selecting the 52 uppercase and lowercase English letter classes.

The dataset files are required if training a model from scratch.

## Model

The application uses a CNN model to classify 52 English alphabet classes.

## Future Improvements

- Improve recognition accuracy for different handwriting styles.
- Extend recognition to numbers and additional symbols.
- Develop a graphical user interface.
- Improve real-time prediction performance.

## License

Add an appropriate license before distributing or permitting reuse of this project.
