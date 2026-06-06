from flask import Flask, render_template, request, redirect, session
import pickle
import pandas as pd
import plotly.express as px

app = Flask(__name__)
app.secret_key = "supersecretkey"

ADMIN_USERNAME = "admin"
ADMIN_PASSWORD = "1234"

# Load trained model
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

# ================= HOME =================
@app.route("/")
def home():
    return render_template("index.html")

# ================= PREDICT =================
@app.route("/predict", methods=["POST"])
def predict():
    features = [
        float(request.form["study"]),
        float(request.form["sleep"]),
        float(request.form["attendance"]),
        float(request.form["previous"]),
        float(request.form["internet"])
    ]

    scaled = scaler.transform([features])
    prediction = model.predict(scaled)[0]

    grade = "A" if prediction > 85 else "B" if prediction > 70 else "C" if prediction > 55 else "D"

    return render_template(
        "index.html",
        prediction_text=f"Predicted Score: {round(prediction,2)}",
        grade_text=f"Grade: {grade}"
    )

# ================= LOGIN =================
@app.route("/login", methods=["GET","POST"])
def login():
    if request.method == "POST":
        if request.form["username"] == ADMIN_USERNAME and request.form["password"] == ADMIN_PASSWORD:
            session["admin"] = True
            return redirect("/dashboard")
        else:
            return "Invalid Credentials"
    return render_template("login.html")

# ================= DASHBOARD =================
@app.route("/dashboard")
def dashboard():
    if not session.get("admin"):
        return redirect("/login")

    data = pd.read_csv("student_dataset.csv")

    avg_score = round(data["final_score"].mean(),2)
    total_students = len(data)

    fig = px.scatter(
        data,
        x="study_hours",
        y="final_score",
        color="attendance",
        title="Study Hours vs Final Score"
    )

    graph = fig.to_html(full_html=False)

    return render_template(
        "dashboard.html",
        avg_score=avg_score,
        total_students=total_students,
        graph=graph
    )
@app.route("/upload", methods=["GET", "POST"])
def upload():
    if not session.get("admin"):
        return redirect("/login")
    if request.method == "POST":
        if "file" not in request.files:
            return "NO File Selected"
        file =request.files["file"]
        if file.filename =="":
            return "NO File Selected"
        if file:
            file.save("student_dataset.csv")
            return "Data set Upload Succesfully!"
    return render_template("upload.html")

if __name__ == "__main__":
    app.run(debug=True)