import math
import os

from flask import Flask, render_template_string, request

app = Flask(__name__)

FEATURES = [
    "Age", "Gender", "ChestPainType", "RestingBP", "Cholesterol",
    "FastingBS", "RestingECG", "MaxHR", "ExerciseAngina", "Oldpeak", "ST_Slope",
]

# AdaBoost ensemble exported from Adaboost.pkl: 50 weighted decision stumps.
# Each tuple is (feature_index, threshold, class_if_<=, class_if_>, weight).
STUMPS = [
    (10, 1.5, 1, 0, 1.49909),
    (2, 0.5, 1, 0, 0.983733),
    (4, 42.5, 1, 0, 0.645004),
    (1, 0.5, 0, 1, 0.680981),
    (9, 1.65, 0, 1, 0.475649),
    (0, 46.5, 0, 1, 0.435124),
    (8, 0.5, 0, 1, 0.38431),
    (5, 0.5, 0, 1, 0.325743),
    (10, 0.5, 0, 1, 0.304239),
    (9, 3.05, 0, 1, 0.171616),
    (7, 180.5, 1, 0, 0.124891),
    (9, 0.05, 1, 0, 0.226829),
    (9, 3.05, 0, 1, 0.041748),
    (7, 180.5, 1, 0, 0.12443),
    (9, 3.05, 0, 1, 0.115507),
    (6, 0.5, 1, 0, 0.152822),
    (4, 156.5, 1, 1, 0.132797),
    (4, 156.5, 1, 0, 0.173094),
    (7, 180.5, 1, 0, 0.156795),
    (0, 38.5, 1, 0, 0.123593),
    (3, 132.5, 0, 1, 0.188715),
    (7, 183.0, 1, 0, 0.123514),
    (9, 0.75, 0, 1, 0.179408),
    (0, 38.5, 1, 0, 0.119124),
    (10, 0.5, 0, 1, 0.15209),
    (4, 278.5, 0, 1, 0.18301),
    (4, 343.0, 1, 0, 0.105244),
    (7, 175.5, 0, 0, 0.05875),
    (7, 175.5, 1, 0, 0.063338),
    (9, 3.05, 0, 1, 0.108291),
    (7, 95.5, 1, 1, 0.044396),
    (7, 95.5, 1, 0, 0.059356),
    (7, 154.5, 0, 1, 0.126677),
    (7, 175.5, 1, 0, 0.17597),
    (7, 109.5, 1, 0, 0.152139),
    (0, 74.5, 1, 0, 0.114338),
    (4, 393.5, 0, 0, 0.041234),
    (4, 393.5, 1, 0, 0.040398),
    (9, 3.05, 0, 1, 0.081274),
    (7, 180.5, 1, 0, 0.072338),
    (4, 191.0, 1, 0, 0.151485),
    (6, 1.5, 1, 0, 0.159863),
    (4, 393.5, 0, 0, 0.052982),
    (4, 393.5, 1, 0, 0.037898),
    (0, 35.5, 1, 0, 0.07745),
    (7, 183.0, 1, 0, 0.060116),
    (7, 183.0, 0, 0, 0.021812),
    (7, 183.0, 1, 0, 0.021577),
    (5, 0.5, 0, 1, 0.128054),
    (4, 393.5, 1, 0, 0.093513),
]


def predict_probability(values):
    """Return the probability of heart disease for one patient.

    `values` must be a list of 11 floats in FEATURES order.
    """
    votes = 0.0
    total_weight = 0.0
    for feature, threshold, class_if_low, class_if_high, weight in STUMPS:
        predicted = class_if_low if values[feature] <= threshold else class_if_high
        votes += weight if predicted == 1 else -weight
        total_weight += weight
    score = 2 * votes / total_weight  # binary AdaBoost decision score
    return 1 / (1 + math.exp(-score))


FIELDS = [
    {"name": "Age", "label": "Age (years)", "type": "number", "min": 1, "max": 120, "step": "1"},
    {"name": "Gender", "label": "Gender", "type": "select",
     "options": [("0", "Female"), ("1", "Male")]},
    {"name": "ChestPainType", "label": "Chest Pain Type", "type": "select",
     "options": [("0", "Asymptomatic (ASY)"), ("1", "Atypical Angina (ATA)"),
                 ("2", "Non-Anginal Pain (NAP)"), ("3", "Typical Angina (TA)")]},
    {"name": "RestingBP", "label": "Resting Blood Pressure (mm Hg)", "type": "number",
     "min": 0, "max": 300, "step": "1"},
    {"name": "Cholesterol", "label": "Serum Cholesterol (mg/dl)", "type": "number",
     "min": 0, "max": 700, "step": "1"},
    {"name": "FastingBS", "label": "Fasting Blood Sugar > 120 mg/dl", "type": "select",
     "options": [("0", "No"), ("1", "Yes")]},
    {"name": "RestingECG", "label": "Resting ECG", "type": "select",
     "options": [("0", "Left Ventricular Hypertrophy"), ("1", "Normal"),
                 ("2", "ST-T Wave Abnormality")]},
    {"name": "MaxHR", "label": "Maximum Heart Rate", "type": "number",
     "min": 0, "max": 300, "step": "1"},
    {"name": "ExerciseAngina", "label": "Exercise-Induced Angina", "type": "select",
     "options": [("0", "No"), ("1", "Yes")]},
    {"name": "Oldpeak", "label": "Oldpeak (ST Depression)", "type": "number",
     "min": -5, "max": 10, "step": "0.1"},
    {"name": "ST_Slope", "label": "ST Segment Slope", "type": "select",
     "options": [("0", "Downsloping"), ("1", "Flat"), ("2", "Upsloping")]},
]
FIELD_MAP = {f["name"]: f for f in FIELDS}

TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Heart Risk Analyzer</title>
  <style>
    * { box-sizing: border-box; }
    body {
      margin: 0;
      min-height: 100vh;
      padding: 40px 16px;
      font-family: "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
      color: #1f2937;
    }
    .container { max-width: 920px; margin: 0 auto; }
    .header { text-align: center; color: #fff; margin-bottom: 28px; }
    .header h1 { margin: 0; font-size: 2.2rem; letter-spacing: -0.5px; }
    .header p { margin: 8px 0 0; opacity: 0.9; }
    .card {
      background: #fff;
      border-radius: 18px;
      box-shadow: 0 20px 50px rgba(0, 0, 0, 0.2);
      padding: 32px;
    }
    .section-title { font-size: 1.1rem; margin: 0 0 20px; }
    .grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
      gap: 18px 22px;
    }
    label {
      display: block;
      font-size: 0.85rem;
      font-weight: 600;
      margin-bottom: 6px;
      color: #374151;
    }
    input, select {
      width: 100%;
      padding: 11px 13px;
      border: 1.5px solid #d1d5db;
      border-radius: 10px;
      font-size: 0.95rem;
      background: #fafafa;
      transition: border-color 0.2s, box-shadow 0.2s, background 0.2s;
    }
    input:focus, select:focus {
      outline: none;
      border-color: #4f46e5;
      box-shadow: 0 0 0 4px rgba(79, 70, 229, 0.15);
      background: #fff;
    }
    .actions { margin-top: 26px; text-align: center; }
    button {
      background: linear-gradient(135deg, #4f46e5, #7c3aed);
      color: #fff;
      border: none;
      padding: 14px 42px;
      border-radius: 999px;
      font-size: 1rem;
      font-weight: 600;
      cursor: pointer;
      box-shadow: 0 10px 25px rgba(79, 70, 229, 0.35);
      transition: transform 0.15s, box-shadow 0.15s;
    }
    button:hover { transform: translateY(-2px); box-shadow: 0 14px 30px rgba(79, 70, 229, 0.45); }
    .alert-error {
      background: #fef2f2;
      color: #991b1b;
      border: 1px solid #fecaca;
      padding: 12px 16px;
      border-radius: 10px;
      margin-bottom: 20px;
      word-break: break-word;
    }
    .result { margin-top: 28px; border-radius: 14px; padding: 24px; color: #fff; }
    .result.high { background: linear-gradient(135deg, #ef4444, #b91c1c); }
    .result.low { background: linear-gradient(135deg, #22c55e, #15803d); }
    .result h2 { margin: 0 0 6px; font-size: 1.4rem; }
    .result p { margin: 0; opacity: 0.95; }
    .bar { height: 12px; background: rgba(255, 255, 255, 0.3); border-radius: 999px; overflow: hidden; margin-top: 16px; }
    .bar span { display: block; height: 100%; background: #fff; border-radius: 999px; }
    .stats { display: flex; gap: 14px; margin-top: 16px; flex-wrap: wrap; }
    .stat {
      flex: 1;
      min-width: 140px;
      background: rgba(255, 255, 255, 0.15);
      border-radius: 10px;
      padding: 12px;
      text-align: center;
    }
    .stat strong { display: block; font-size: 1.4rem; }
    .disclaimer { margin-top: 22px; font-size: 0.8rem; color: #6b7280; text-align: center; }
    .footer { text-align: center; color: #fff; opacity: 0.85; font-size: 0.8rem; margin-top: 24px; }
  </style>
</head>
<body>
  <div class="container">
    <div class="header">
      <h1>Heart Risk Analyzer</h1>
      <p>Enter the patient's clinical details to estimate heart disease risk using an AdaBoost model.</p>
    </div>

    <div class="card">
      {% if error %}
        <div class="alert-error">{{ error }}</div>
      {% endif %}

      <form method="post" action="/">
        <h3 class="section-title">Patient Information</h3>
        <div class="grid">
          {% for f in fields %}
          <div>
            <label for="{{ f.name }}">{{ f.label }}</label>
            {% if f.type == "select" %}
              <select id="{{ f.name }}" name="{{ f.name }}" required>
                <option value="" disabled {% if not values.get(f.name) %}selected{% endif %}>Select...</option>
                {% for val, lab in f.options %}
                  <option value="{{ val }}" {% if values.get(f.name) == val %}selected{% endif %}>{{ lab }}</option>
                {% endfor %}
              </select>
            {% else %}
              <input id="{{ f.name }}" name="{{ f.name }}" type="number"
                     min="{{ f.min }}" max="{{ f.max }}" step="{{ f.step }}"
                     value="{{ values.get(f.name, '') }}" placeholder="Enter value" required>
            {% endif %}
          </div>
          {% endfor %}
        </div>

        <div class="actions">
          <button type="submit">Predict Risk</button>
        </div>
      </form>

      {% if result %}
        <div class="result {{ 'high' if result.at_risk else 'low' }}">
          <h2>{{ "High Risk of Heart Disease" if result.at_risk else "Low Risk of Heart Disease" }}</h2>
          <p>The model's prediction for this patient is shown below.</p>
          <div class="bar"><span style="width: {{ result.risk }}%;"></span></div>
          <div class="stats">
            <div class="stat"><strong>{{ result.risk }}%</strong>Disease probability</div>
            <div class="stat"><strong>{{ result.safe }}%</strong>No-disease probability</div>
          </div>
        </div>
      {% endif %}

      <p class="disclaimer">
        This tool is for educational purposes only and is not a substitute for professional medical advice, diagnosis, or treatment.
      </p>
    </div>

    <div class="footer">Powered by Flask</div>
  </div>
</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    error = None
    values = {}

    if request.method == "POST":
        values = request.form.to_dict()
        try:
            inputs = []
            for name in FEATURES:
                raw = values.get(name, "").strip()
                if raw == "":
                    raise ValueError(f"Please fill in: {FIELD_MAP[name]['label']}.")
                try:
                    inputs.append(float(raw))
                except ValueError:
                    raise ValueError(f"'{FIELD_MAP[name]['label']}' must be a valid number.")

            risk = predict_probability(inputs)
            result = {
                "at_risk": risk > 0.5,
                "risk": round(risk * 100, 1),
                "safe": round((1 - risk) * 100, 1),
            }
        except ValueError as exc:
            error = str(exc)

    return render_template_string(
        TEMPLATE, fields=FIELDS, values=values, result=result, error=error
    )


@app.route("/health")
def health():
    return {"status": "ok"}, 200


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
