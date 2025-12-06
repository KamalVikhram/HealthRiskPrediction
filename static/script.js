const form = document.getElementById("risk-form");

const bmiInput = document.getElementById("bmi");
const heightInput = document.getElementById("height_cm");
const weightInput = document.getElementById("weight_kg");

const stepsInput = document.getElementById("steps_per_day");
const activitySelect = document.getElementById("activity");

const scoreFg = document.getElementById("score-fg");
const scoreValue = document.getElementById("score-value");
const scoreText = document.getElementById("score-text");
const riskChip = document.getElementById("risk-chip");
const probDisplay = document.getElementById("prob-display");

const factorsUpList = document.getElementById("factors-up");
const factorsDownList = document.getElementById("factors-down");
const suggestionsList = document.getElementById("suggestions-list");
const professionSuggestionsList = document.getElementById("profession-suggestions-list");

// BMI auto-calc
function recalcBMI() {
    const h_cm = parseFloat(heightInput.value);
    const w_kg = parseFloat(weightInput.value);
    if (!h_cm || !w_kg) return;

    const h_m = h_cm / 100.0;
    if (h_m <= 0) return;

    const bmi = w_kg / (h_m * h_m);
    if (!isNaN(bmi) && isFinite(bmi)) {
        bmiInput.value = bmi.toFixed(1);
    }
}

heightInput.addEventListener("input", recalcBMI);
weightInput.addEventListener("input", recalcBMI);

// Steps -> activity mapping
function updateActivityFromSteps() {
    const steps = parseFloat(stepsInput.value || "0");

    let lvl = "Sedentary";
    if (steps >= 10000) {
        lvl = "Active";
    } else if (steps >= 6000) {
        lvl = "Moderate";
    } else if (steps >= 3000) {
        lvl = "Light";
    } else {
        lvl = "Sedentary";
    }

    activitySelect.value = lvl;
}

stepsInput.addEventListener("input", updateActivityFromSteps);

// Score circle animation (0–100%)
function setScoreCircle(percent, category) {
    const clamped = Math.max(0, Math.min(100, percent));
    const radius = 50;
    const circumference = 2 * Math.PI * radius;

    const offset = circumference * (1 - clamped / 100);
    scoreFg.style.strokeDasharray = `${circumference}`;
    scoreFg.style.strokeDashoffset = `${offset}`;

    scoreValue.textContent = `${clamped.toFixed(0)}%`;
    scoreText.textContent = "Heart risk score";

    scoreFg.classList.remove("score-low", "score-medium", "score-high");
    if (category === "Low") {
        scoreFg.classList.add("score-low");
    } else if (category === "Moderate") {
        scoreFg.classList.add("score-medium");
    } else if (category === "High") {
        scoreFg.classList.add("score-high");
    }
}

// Form submit
form.addEventListener("submit", async (e) => {
    e.preventDefault();

    const payload = {
        age: document.getElementById("age").value,
        gender: document.getElementById("gender").value,
        height_cm: document.getElementById("height_cm").value,
        weight_kg: document.getElementById("weight_kg").value,
        bmi: document.getElementById("bmi").value,
        chol: document.getElementById("chol").value,
        sys_bp: document.getElementById("sys_bp").value,
        dia_bp: document.getElementById("dia_bp").value,
        glucose: document.getElementById("glucose").value,
        heart_rate: document.getElementById("heart_rate").value,
        smoker: document.getElementById("smoker").value,
        cigs_per_day: document.getElementById("cigs_per_day").value,
        diabetes: document.getElementById("diabetes").value,
        family_history: document.getElementById("family_history").value,
        steps_per_day: document.getElementById("steps_per_day").value,
        activity: document.getElementById("activity").value,
        profession: document.getElementById("profession").value,
        work_hours: document.getElementById("work_hours").value,
        // advanced
        education: document.getElementById("education").value,
        bp_meds: document.getElementById("bp_meds").value,
        prev_stroke: document.getElementById("prev_stroke").value,
        prev_hyp: document.getElementById("prev_hyp").value,
    };

    // Loading state
    scoreValue.textContent = "--";
    scoreText.textContent = "Calculating…";
    riskChip.textContent = "Risk band: calculating…";
    riskChip.className = "risk-chip risk-unknown";
    probDisplay.textContent = "Estimating risk…";
    factorsUpList.innerHTML = "";
    factorsDownList.innerHTML = "";
    suggestionsList.innerHTML = "";
    professionSuggestionsList.innerHTML = "";

    try {
        const res = await fetch("/predict", {
            method: "POST",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify(payload)
        });

        if (!res.ok) {
            throw new Error("Server error");
        }

        const data = await res.json();

        const category = data.risk_category;
        const prob = data.risk_probability; // 0–1
        const percent = prob * 100;

        const factorsUp = data.factors_up || [];
        const factorsDown = data.factors_down || [];
        const suggestions = data.suggestions || [];
        const professionSuggestions = data.profession_suggestions || [];

        setScoreCircle(percent, category);

        riskChip.className = "risk-chip";
        if (category === "Low") riskChip.classList.add("risk-low");
        else if (category === "Moderate") riskChip.classList.add("risk-medium");
        else if (category === "High") riskChip.classList.add("risk-high");
        else riskChip.classList.add("risk-unknown");

        riskChip.textContent = `Risk band: ${category}`;
        probDisplay.textContent = `Estimated heart risk (model): ${percent.toFixed(1)}%`;

        factorsUpList.innerHTML = "";
        factorsUp.forEach((f) => {
            const li = document.createElement("li");
            li.textContent = f;
            factorsUpList.appendChild(li);
        });

        factorsDownList.innerHTML = "";
        factorsDown.forEach((f) => {
            const li = document.createElement("li");
            li.textContent = f;
            factorsDownList.appendChild(li);
        });

        suggestionsList.innerHTML = "";
        suggestions.forEach((f) => {
            const li = document.createElement("li");
            li.textContent = f;
            suggestionsList.appendChild(li);
        });

        professionSuggestionsList.innerHTML = "";
        professionSuggestions.forEach((f) => {
            const li = document.createElement("li");
            li.textContent = f;
            professionSuggestionsList.appendChild(li);
        });

    } catch (err) {
        console.error(err);
        riskChip.textContent = "Risk band: error";
        riskChip.className = "risk-chip risk-unknown";
        probDisplay.textContent = "Could not compute risk.";
        setScoreCircle(0, "Low");
    }
});

// initial
setScoreCircle(0, "Low");
recalcBMI();
updateActivityFromSteps();