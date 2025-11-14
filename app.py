import tkinter as tk
from tkinter import messagebox, ttk
import joblib
import numpy as np
import google.generativeai as genai
import os

# ================================================
# 1️⃣ CONFIGURATION
# ================================================
MODEL_PATH = "stroke_random_forest_model.pkl"
SCALER_PATH = "scaler.pkl"
ENCODER_PATH = "encoders.pkl"  # new
GEMINI_API_KEY = "AIzaSyDyS2vVU9R3n3qx8_g6IX_wgqkQfYoSyLg"  # replace safely!

# Configure Gemini
genai.configure(api_key=GEMINI_API_KEY)
model_ai = genai.GenerativeModel("gemini-2.0-flash")

# ================================================
# 2️⃣ LOAD MODEL, SCALER & ENCODERS
# ================================================
for path in [MODEL_PATH, SCALER_PATH, ENCODER_PATH]:
    if not os.path.exists(path):
        messagebox.showerror("Error", f"Required file missing: {path}")
        raise FileNotFoundError(f"Missing file: {path}")

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)
encoders = joblib.load(ENCODER_PATH)

# ================================================
# 3️⃣ TKINTER APP UI SETUP
# ================================================
root = tk.Tk()
root.title("🧠 Stroke Prediction & AI Health Suggestions")
root.geometry("900x700")
root.configure(bg="#f4f6f8")

style = ttk.Style()
style.configure("TLabel", background="#f4f6f8", font=("Segoe UI", 11))
style.configure("TButton", font=("Segoe UI", 11, "bold"), padding=8)
style.configure("Header.TLabel", font=("Segoe UI", 18, "bold"), background="#f4f6f8")

header = ttk.Label(root, text="🩺 Stroke Prediction System with AI Suggestions", style="Header.TLabel")
header.pack(pady=20)

# ================================================
# 4️⃣ INPUT FORM
# ================================================
form_frame = ttk.Frame(root)
form_frame.pack(pady=10)

fields = {
    "Gender": list(encoders["gender"].classes_),
    "Age": None,
    "Hypertension": ["No", "Yes"],
    "Heart Disease": ["No", "Yes"],
    "Ever Married": list(encoders["ever_married"].classes_),
    "Work Type": list(encoders["work_type"].classes_),
    "Residence Type": list(encoders["Residence_type"].classes_),
    "Avg Glucose Level": None,
    "BMI": None,
    "Smoking Status": list(encoders["smoking_status"].classes_)
}

widgets = {}
for i, (label, options) in enumerate(fields.items()):
    ttk.Label(form_frame, text=label).grid(row=i, column=0, sticky="w", padx=10, pady=6)
    if options:
        combo = ttk.Combobox(form_frame, values=options, state="readonly", width=22)
        combo.current(0)
        combo.grid(row=i, column=1, padx=10, pady=6)
        widgets[label] = combo
    else:
        entry = ttk.Entry(form_frame, width=25)
        entry.grid(row=i, column=1, padx=10, pady=6)
        widgets[label] = entry

# ================================================
# 5️⃣ PREDICTION FUNCTION
# ================================================
def predict_and_suggest():
    try:
        # Convert categorical fields using saved encoders
        input_data = {}

        for col, encoder in encoders.items():
            gui_key = col.replace("_", " ").title() if col != "Residence_type" else "Residence Type"
            input_data[col] = encoder.transform([widgets[gui_key].get()])[0]

        # Handle numeric & binary
        input_data["age"] = float(widgets["Age"].get())
        input_data["hypertension"] = 1 if widgets["Hypertension"].get() == "Yes" else 0
        input_data["heart_disease"] = 1 if widgets["Heart Disease"].get() == "Yes" else 0
        input_data["avg_glucose_level"] = float(widgets["Avg Glucose Level"].get())
        input_data["bmi"] = float(widgets["BMI"].get())

        # Align feature order
        ordered_features = ['gender', 'age', 'hypertension', 'heart_disease', 'ever_married',
                            'work_type', 'Residence_type', 'avg_glucose_level', 'bmi', 'smoking_status']
        values = [input_data[col] for col in ordered_features]

        # Scale input
        input_scaled = scaler.transform([values])
        prob = model.predict_proba(input_scaled)[0][1]
        prediction = 1 if prob >= 0.3 else 0  # threshold adjustment

        result_text = "⚠️ Stroke Likely Detected!" if prediction == 1 else "✅ No Stroke Detected."
        result_label.config(text=result_text, foreground="red" if prediction == 1 else "green")

        # =====================================
        # Generate Gemini AI suggestion
        # =====================================
        patient_info = {k: widgets[k].get() if k in widgets else input_data.get(k, "") for k in fields.keys()}
        prompt = f"""
        A patient with the following health details:
        {patient_info}

        Model prediction: {result_text}
        Based on this, suggest 3 personalized medical or lifestyle recommendations
        to reduce or manage stroke risk in simple language.
        """

        ai_response = model_ai.generate_content(prompt)
        suggestion_box.delete("1.0", tk.END)
        suggestion_box.insert(tk.END, ai_response.text.strip())

    except Exception as e:
        messagebox.showerror("Error", f"Please check your input values.\n\n{e}")

# ================================================
# 6️⃣ RESULT + BUTTONS
# ================================================
btn = ttk.Button(root, text="🔍 Predict & Get Suggestions", command=predict_and_suggest)
btn.pack(pady=15)

result_label = ttk.Label(root, text="", font=("Segoe UI", 14, "bold"))
result_label.pack(pady=10)

# ================================================
# 7️⃣ AI SUGGESTIONS OUTPUT BOX
# ================================================
ttk.Label(root, text="🤖 AI-Powered Suggestions:", style="Header.TLabel").pack(pady=10)
suggestion_box = tk.Text(root, width=100, height=10, wrap="word", font=("Segoe UI", 11))
suggestion_box.pack(pady=10)

# ================================================
# 8️⃣ RUN APP
# ================================================
root.mainloop()
