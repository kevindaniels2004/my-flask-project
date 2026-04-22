from flask import Flask, render_template, request
from gradient_descent import run_training
import os

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def index():
    sample_size = 1500.0
    if request.method == "POST":
        form_value = request.form.get("sample_size", "").strip()
        if form_value:
            sample_size = float(form_value)

    results = run_training(sample_size=sample_size)
    return render_template("index.html", results=results)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)