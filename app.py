import sys
from pathlib import Path

from flask import Flask, render_template_string, request

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from src.prediction import predict_disease

app = Flask(__name__)

HTML = """
<!DOCTYPE html>
<html>
<head>
    <title>Pulmonary AI</title>
</head>
<body>

    <h1>Multimodal Pulmonary Disease Analysis</h1>

    <form method="POST" enctype="multipart/form-data">

        <label>Upload Chest X-ray:</label>
        <input type="file" name="image" accept="image/*" required>

        <br><br>

        <label>Enter Clinical Text:</label>
        <textarea name="clinical_text" required></textarea>

        <br><br>

        <button type="submit">Predict</button>

    </form>

    {% if result %}
        <h2>Predicted Class: {{ result }}</h2>
        <p>This is an experimental research output, not a medical diagnosis.</p>
    {% endif %}

</body>
</html>
"""

@app.route("/", methods=["GET", "POST"])
def home():

    result = None

    if request.method == "POST":

        uploaded_file = request.files["image"]

        clinical_text = request.form["clinical_text"]

        if uploaded_file and uploaded_file.filename:

            temp_path = ROOT / "uploaded_image.jpg"

            uploaded_file.save(temp_path)

            try:
                result = predict_disease(
                    str(temp_path),
                    clinical_text
                )
            finally:
                if temp_path.exists():
                    temp_path.unlink()

    return render_template_string(
        HTML,
        result=result
    )

if __name__ == "__main__":

    app.run(
        debug=True
    )