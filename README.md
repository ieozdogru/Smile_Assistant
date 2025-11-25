# 😊 Smile Assistant (Gülümseme Asistanı)

A real-time AI application that detects smiles and automatically captures photos when you're happy!

## Features
- **Real-time Face Detection**: Uses MediaPipe Face Mesh for accurate facial landmark detection.
- **Smile Scoring**: Calculates a "Happiness Score" based on your facial expressions.
- **Auto-Capture**: Automatically saves a photo when your happiness score exceeds a threshold.
- **Privacy Focused**: Runs entirely locally on your machine.

## Prerequisites
- Python 3.8 or higher (Python 3.10/3.11 recommended)
- A webcam

## Installation

1. **Clone or Download** this repository.

2. **Create a Virtual Environment** (Recommended):
   ```bash
   # Windows
   python -m venv venv
   .\venv\Scripts\activate

   # Mac/Linux
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

1. **Run the App**:
   ```bash
   streamlit run app.py
   ```

2. **Grant Permissions**: Allow the browser to access your webcam.

3. **Smile!**: 
   - The bar on the left shows your current happiness score.
   - Adjust the "Smile Threshold" in the sidebar if it's too hard or too easy.
   - When the bar turns green and hits the threshold, the app will snap a photo!

4. **View Photos**: Check the `captured_smiles` folder in the project directory.

## Troubleshooting
- **Webcam not working?** Make sure no other app is using the camera.
- **Slow performance?** Try closing other applications or reducing the resolution in the code if you're comfortable with Python.

## Technologies
- [Streamlit](https://streamlit.io/)
- [MediaPipe](https://developers.google.com/mediapipe)
- [OpenCV](https://opencv.org/)
