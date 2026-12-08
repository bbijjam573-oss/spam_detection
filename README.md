# SMS Spam Detector

A minimal browser interface for an SMS spam detector. The server uses **aiohttp** and a Multinomial Naive Bayes model trained on the included sample messages. No Streamlit, external dataset download, or frontend framework is required.

## Run

Requires Python 3.9+.

```powershell
py -m pip install -r requirements.txt
py app.py
```

Open [http://127.0.0.1:8080](http://127.0.0.1:8080) in your browser. Press `Ctrl+C` in the terminal to stop the server.

The sample training set is small and intended for learning. Predictions and confidence values are not suitable for real-world filtering.
