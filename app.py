from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

# Load trained model and scaler
model = joblib.load("model/exam_model.pkl")
scaler = joblib.load("model/scaler.pkl")


@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    probability = None
    reason = None
    suggestion = None

    if request.method == "POST":
        # Get user inputs
        study_hours = float(request.form["study_hours"])
        previous_score = float(request.form["previous_score"])

        # -------- Feature Engineering --------
        study_efficiency = previous_score / (study_hours + 0.1)

        if previous_score < 40:
            performance_level = 0
        elif previous_score < 70:
            performance_level = 1
        else:
            performance_level = 2

        high_study_commitment = 1 if study_hours >= 4 else 0

        # Create input dataframe
        input_data = pd.DataFrame({
            "Study Hours": [study_hours],
            "Previous Exam Score": [previous_score],
            "study_efficiency": [study_efficiency],
            "performance_level": [performance_level],
            "high_study_commitment": [high_study_commitment]
        })

        # Scale input
        input_scaled = scaler.transform(input_data)

        # -------- Prediction --------
        prob = model.predict_proba(input_scaled)[0][1]
        probability = round(prob, 2)
        prediction = "PASS" if prob >= 0.5 else "FAIL"

        # -------- Explanation Logic --------
        if prediction == "FAIL":
            if previous_score < 40:
                reason = "Low previous exam performance"
            elif study_hours < 3:
                reason = "Insufficient study hours"
            else:
                reason = "Low study consistency and performance"
        else:
            if previous_score >= 70 and study_hours >= 4:
                reason = "Strong academic performance and good study habits"
            else:
                reason = "Adequate preparation with room for improvement"

        # -------- Personalized Suggestions --------
        if prediction == "FAIL":
            if study_hours < 3:
                suggestion = "Increase daily study hours to at least 4–5 hours."
            elif previous_score < 40:
                suggestion = "Focus on revising fundamentals and practicing more questions."
            else:
                suggestion = "Improve consistency and follow a structured study plan."
        else:
            if probability > 0.8:
                suggestion = "Excellent work! Maintain your current study routine."
            else:
                suggestion = "Good progress. A little more focused revision can boost results."

    return render_template(
        "index.html",
        prediction=prediction,
        probability=probability,
        reason=reason,
        suggestion=suggestion
    )


if __name__ == "__main__":
    app.run(debug=True)
