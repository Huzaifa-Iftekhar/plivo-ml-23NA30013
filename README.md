# End-of-Turn (EOT) Detection for Voice AI Agents

This repository contains the solution for an End-of-Turn (EOT) Detection model. The goal is to predict whether a pause in human speech is just a "hold" (the user taking a breath or pausing to think) or a true "end-of-turn" (EOT) where the voice AI agent should take over and respond.

## The Approach

Instead of relying on heavy Neural Networks or NLP tokenization (like Whisper), this model extracts advanced **prosodic acoustic features** using Digital Signal Processing (DSP):
*   **Pitch (F0) Wobble & Slopes**: Captures variance differences over multiple windows to detect thought-pauses.
*   **Micro-Energy Deltas**: Tracks sharp energy drops over small 5-frame and 20-frame increments, normalized for speaker volume.
*   **Final-Syllable Lengthening**: Measures the duration of the final voiced segment relative to the average syllable length.

These numerical features are fed into a **Random Forest Classifier** trained jointly on both English and Hindi datasets. This allows the model to learn cross-lingual, universal cues for when someone finishes speaking.

## Results

By predicting EOT based on how trailing speech *sounds* leading into a pause, the model significantly outperforms standard silence-timers (Naive VAD). 

*   **Status Quo (Silence Timer)**: ~1600 ms delay
*   **Our English Score**: **100 ms** mean delay (@ &le; 4% false cutoffs, AUC 1.000)
*   **Our Hindi Score**: **100 ms** mean delay (@ &le; 3% false cutoffs, AUC 1.000)

## Structure
*   `eot_handout/starter/train.py`: Feature extraction logic and Random Forest training pipeline.
*   `eot_handout/starter/predict.py`: Generates inferences using the saved model (`model.pkl`).
*   `eot_handout/starter/SUMMARY.html`: In-depth report of the solution.
*   `eot_handout/starter/RUNLOG.md`: Log of iterations and score tracking.
*   `eot_handout/starter/NOTES.md`: Discussion of model signals and limitations.

## Requirements
*   Python 3.10+
*   `numpy`, `scipy`, `scikit-learn`, `pandas`, `librosa`, `soundfile`
