from flask import Flask, request, jsonify, render_template
import joblib

app = Flask(__name__)

# Load trained model
model = joblib.load("expense_model.pkl")

# Home page (web form)
@app.route("/", methods=["GET", "POST"])
def home():
    prediction = ""
    if request.method == "POST":
        expense = request.form.get("expense")
        if expense:
            prediction = model.predict([expense])[0]
    return render_template("index.html", prediction=prediction)

# API route for programmatic access
@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    if "description" not in data:
        return jsonify({"error": "Provide 'description' in JSON"}), 400
    text = data["description"]
    category = model.predict([text])[0]
    return jsonify({"predicted_category": category})

if __name__ == "__main__":
    app.run(debug=True)
