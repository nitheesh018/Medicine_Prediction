from flask import Flask, render_template, request, redirect, url_for, flash, send_file
from flask_login import LoginManager, login_user, logout_user, login_required, current_user
from werkzeug.security import generate_password_hash, check_password_hash
from models.user import db, User

import pandas as pd
import pickle
from fpdf import FPDF
import io

# Initialize Flask app
app = Flask(__name__)
app.secret_key = 'secret_key_here'

# Configure DB
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///users.db'
db.init_app(app)

# Setup login manager
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = "login"

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# Load ML model and metadata
with open("model/disease_model.pkl", "rb") as f:
    model = pickle.load(f)
with open("model/label_encoder.pkl", "rb") as f:
    le = pickle.load(f)

symptoms = pd.read_csv("data/Training.csv").drop(columns=["prognosis"]).columns.tolist()
desc_df = pd.read_csv("data/description.csv")
med_df = pd.read_csv("data/medications.csv")
prec_df = pd.read_csv("data/precautions_df.csv")
diet_df = pd.read_csv("data/diets.csv")

# ----------- ROUTES -----------

@app.route("/", methods=["GET", "POST"])
@login_required
def index():
    result = None
    if request.method == "POST":
        selected = request.form.getlist("symptoms")
        input_dict = {s: 1 if s in selected else 0 for s in symptoms}
        input_df = pd.DataFrame([input_dict])
        prediction = model.predict(input_df)
        disease = le.inverse_transform(prediction)[0]

        desc = desc_df[desc_df['Disease'] == disease]['Description'].values
        meds = med_df[med_df['Disease'] == disease]['Medication'].values
        prec = prec_df[prec_df['Disease'] == disease].iloc[:, 1:].values
        diet = diet_df[diet_df['Disease'] == disease]['Diet'].values

        result = {
            "disease": disease,
            "description": desc[0] if len(desc) else "N/A",
            "medications": meds[0] if len(meds) else "N/A",
            "precautions": ', '.join(prec[0]) if len(prec) else "N/A",
            "diet": diet[0] if len(diet) else "N/A"
        }

    return render_template("index.html", symptoms=symptoms, result=result)

@app.route("/download", methods=["POST"])
@login_required
def download():
    disease = request.form['disease']
    description = request.form['description']
    medications = request.form['medications']
    precautions = request.form['precautions']
    diet = request.form['diet']

    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", size=12)
    pdf.cell(200, 10, txt="Diagnosis Report", ln=True, align='C')
    pdf.ln(10)
    pdf.multi_cell(0, 10, txt=f"Disease: {disease}")
    pdf.multi_cell(0, 10, txt=f"Description: {description}")
    pdf.multi_cell(0, 10, txt=f"Medications: {medications}")
    pdf.multi_cell(0, 10, txt=f"Precautions: {precautions}")
    pdf.multi_cell(0, 10, txt=f"Diet: {diet}")

    pdf_bytes = pdf.output(dest='S').encode('latin1')
    pdf_stream = io.BytesIO(pdf_bytes)

    return send_file(
        pdf_stream,
        mimetype='application/pdf',
        as_attachment=True,
        download_name="diagnosis_report.pdf"
    )

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        email = request.form["email"]
        password = request.form["password"]

        #  Gmail Validation
        if not email.endswith("@gmail.com"):
            flash("Only Gmail addresses are allowed.")
            return redirect("/register")

        existing = User.query.filter_by(email=email).first()
        if existing:
            flash("Email already registered!")
            return redirect("/register")

        hashed_password = generate_password_hash(password)
        new_user = User(email=email, password=hashed_password)
        db.session.add(new_user)
        db.session.commit()
        flash("Registration successful. Please login.")
        return redirect("/login")
    return render_template("register.html")

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form["email"]
        password = request.form["password"]
        user = User.query.filter_by(email=email).first()
        if user and check_password_hash(user.password, password):
            login_user(user)
            return redirect("/")
        flash("Invalid login credentials.")
    return render_template("login.html")

@app.route("/logout")
@login_required
def logout():
    logout_user()
    return redirect("/login")

# ----------- MAIN -----------

if __name__ == "__main__":
    with app.app_context():
        db.create_all()
    app.run(debug=True)
