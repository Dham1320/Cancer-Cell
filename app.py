from flask import Flask, render_template, request, redirect, url_for, session, flash, send_file
import pandas as pd
import os
import sqlite3
from werkzeug.security import generate_password_hash, check_password_hash
import joblib

# GRAPH IMPORTS
import matplotlib.pyplot as plt
from io import BytesIO
import base64

app = Flask(__name__)
app.secret_key = "replace-with-secure-key"

DB_NAME = "users.db"
LAST_FILE = "last_prediction_results.csv"

# ------------------------------------
# LOAD MODEL & SCALER
# ------------------------------------
model = joblib.load("cancer_model.pkl")
scaler = joblib.load("scaler.pkl")


# ------------------------------------
# INIT DATABASE
# ------------------------------------
def init_db():
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL
        );
    """)
    conn.commit()
    conn.close()

init_db()


# ------------------------------------
# LOGIN REQUIRED DECORATOR
# ------------------------------------
def login_required(route_func):
    def wrapper(*args, **kwargs):
        if "user" not in session:
            flash("Please login first!", "warning")
            return redirect(url_for("login"))
        return route_func(*args, **kwargs)
    wrapper.__name__ = route_func.__name__
    return wrapper


# ------------------------------------
# REGISTER
# ------------------------------------
@app.route("/register", methods=["GET", "POST"])
def register():
    if "user" in session:
        return redirect(url_for("index"))

    if request.method == "POST":
        username = request.form["username"]
        email = request.form["email"]
        password = generate_password_hash(request.form["password"])

        conn = sqlite3.connect(DB_NAME)
        c = conn.cursor()
        try:
            c.execute(
                "INSERT INTO users (username, email, password) VALUES (?, ?, ?)",
                (username, email, password)
            )
            conn.commit()
            flash("Registration successful! Please login.", "success")
            return redirect(url_for("login"))
        except:
            flash("Username or Email already exists!", "danger")
        finally:
            conn.close()

    return render_template("register.html")


# ------------------------------------
# LOGIN
# ------------------------------------
@app.route("/login", methods=["GET", "POST"])
def login():
    if "user" in session:
        return redirect(url_for("index"))

    if request.method == "POST":
        email = request.form["email"]
        password = request.form["password"]

        conn = sqlite3.connect(DB_NAME)
        c = conn.cursor()
        c.execute("SELECT * FROM users WHERE email=?", (email,))
        user = c.fetchone()
        conn.close()

        if user and check_password_hash(user[3], password):
            session["user"] = user[1]
            flash("Login successful!", "success")
            return redirect(url_for("index"))
        else:
            flash("Invalid email or password!", "danger")

    return render_template("login.html")


# ------------------------------------
# LOGOUT
# ------------------------------------
@app.route("/logout")
def logout():
    session.clear()
    flash("Logged out successfully!", "info")
    return redirect(url_for("login"))


# ------------------------------------
# HOME
# ------------------------------------
@app.route("/")
@login_required
def index():
    return render_template("index.html", user=session["user"])


# ------------------------------------
# UPLOAD CSV
# ------------------------------------
@app.route("/upload", methods=["GET", "POST"])
@login_required
def upload():
    if request.method == "POST":
        file = request.files["file"]

        if not file.filename.endswith(".csv"):
            flash("Please upload a CSV file only!", "danger")
            return redirect(url_for("upload"))

        df = pd.read_csv(file)

        scaled = scaler.transform(df)
        preds = model.predict(scaled)
        probs = model.predict_proba(scaled)

        df["Benign_Probability"] = probs[:, 0].round(4)
        df["Malignant_Probability"] = probs[:, 1].round(4)
        df["Final Diagnosis"] = ["Benign" if p == 0 else "Malignant" for p in preds]

        df.to_csv(LAST_FILE, index=False)

        flash("Prediction completed successfully!", "success")
        return redirect(url_for("preview"))

    return render_template("upload.html")


# ------------------------------------
# PREVIEW
# ------------------------------------
@app.route("/preview")
@login_required
def preview():
    if not os.path.exists(LAST_FILE):
        flash("No file uploaded yet!", "warning")
        return redirect(url_for("upload"))

    df = pd.read_csv(LAST_FILE)
    return render_template(
        "preview.html",
        table=df.to_html(classes="table table-bordered", index=False)
    )


# ------------------------------------
# CREATE CHARTS (COUNT BASED)
# ------------------------------------
def create_charts(benign_count, malignant_count):
    labels = ["Benign", "Malignant"]
    values = [benign_count, malignant_count]

    # PIE CHART
    plt.figure()
    plt.pie(values, labels=labels, autopct="%1.1f%%", startangle=90)
    plt.axis("equal")

    pie_buf = BytesIO()
    plt.savefig(pie_buf, format="png", bbox_inches="tight")
    pie_buf.seek(0)
    pie_chart = base64.b64encode(pie_buf.getvalue()).decode()
    plt.close()

    # BAR CHART
    plt.figure()
    plt.bar(labels, values)
    plt.ylabel("Number of Cases")

    bar_buf = BytesIO()
    plt.savefig(bar_buf, format="png", bbox_inches="tight")
    bar_buf.seek(0)
    bar_chart = base64.b64encode(bar_buf.getvalue()).decode()
    plt.close()

    return pie_chart, bar_chart


# ------------------------------------
# RESULT (COUNT OF 5 CASES)
# ------------------------------------
@app.route("/result")
@login_required
def result():
    if not os.path.exists(LAST_FILE):
        flash("No prediction file found!", "warning")
        return redirect(url_for("upload"))

    df = pd.read_csv(LAST_FILE)

    # TAKE FIRST 5 SAMPLES
    df_5 = df.head(5)

    # COUNT DIAGNOSIS
    benign_count = (df_5["Final Diagnosis"] == "Benign").sum()
    malignant_count = (df_5["Final Diagnosis"] == "Malignant").sum()

    # MAJORITY VOTING
    final_prediction = (
        "Benign" if benign_count > malignant_count else "Malignant"
    )

    pie_chart, bar_chart = create_charts(
        benign_count, malignant_count
    )

    return render_template(
        "result.html",
        prediction=final_prediction,
        benign_count=benign_count,
        malignant_count=malignant_count,
        pie_chart=pie_chart,
        bar_chart=bar_chart
    )


# ------------------------------------
# HISTORY
# ------------------------------------
@app.route("/history")
@login_required
def history():
    if not os.path.exists(LAST_FILE):
        flash("No history found!", "danger")
        return redirect(url_for("index"))

    df = pd.read_csv(LAST_FILE)
    return render_template(
        "history.html",
        table=df.to_html(classes="table table-striped", index=False)
    )


# ------------------------------------
# ABOUT
# ------------------------------------
@app.route("/about")
@login_required
def about():
    return render_template("about.html")


# ------------------------------------
# DOWNLOAD CSV
# ------------------------------------
@app.route("/download")
@login_required
def download():
    if not os.path.exists(LAST_FILE):
        flash("No file available for download", "danger")
        return redirect(url_for("index"))

    return send_file(LAST_FILE, as_attachment=True)


# ------------------------------------
# MAIN
# ------------------------------------
if __name__ == "__main__":
    app.run(debug=True)
