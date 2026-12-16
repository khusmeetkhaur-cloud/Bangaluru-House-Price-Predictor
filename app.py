from flask import Flask, render_template, request
from pathlib import Path
import pandas as pd
import joblib
import os

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent

# Load the saved preprocessing + prediction pipeline
model = joblib.load(BASE_DIR / "house_model.lb")

# Read the cleaned dataset to populate the location dropdown
data = pd.read_csv(BASE_DIR / "Cleaned_data.csv")

locations = sorted(data["location"].dropna().unique().tolist())


@app.route("/")
def index():
    return render_template("index.html", locations=locations)


@app.route("/predict", methods=["POST"])
def predict():
    try:
        location = request.form.get("location", "").strip()
        total_sqft = float(request.form.get("total_sqft", ""))
        bath = float(request.form.get("bath", ""))
        bhk = int(request.form.get("bhk", ""))

        if not location or total_sqft <= 0 or bath <= 0 or bhk <= 0:
            raise ValueError("Please enter valid house details.")

        # Keep the feature names and order the same as in model training.
        input_data = pd.DataFrame(
            [[location, total_sqft, bath, bhk]],
            columns=["location", "total_sqft", "bath", "bhk"]
        )

        prediction = float(model.predict(input_data)[0])

        return render_template(
            "index.html",
            locations=locations,
            prediction=prediction
        )

    except (TypeError, ValueError):
        return render_template(
            "index.html",
            locations=locations,
            error="Please enter valid values in all fields."
        )


if __name__ == "__main__":
    # Render provides the port through the PORT environment variable.
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
