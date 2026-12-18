
const newsInput = document.getElementById("newsInput");
const charCount = document.getElementById("charCount");

// Character counter
newsInput.addEventListener("input", function () {
    charCount.textContent = newsInput.value.length + " characters";
});


// Clear input
function clearText() {
    newsInput.value = "";
    charCount.textContent = "0 characters";
    document.getElementById("result").classList.add("hidden");
}


// Analyze news
async function analyzeNews() {

    const news = newsInput.value.trim();

    if (!news) {
        alert("Please enter a news article.");
        return;
    }

    const loading = document.getElementById("loading");
    const result = document.getElementById("result");
    const button = document.getElementById("analyzeBtn");

    result.classList.add("hidden");
    loading.classList.remove("hidden");
    button.disabled = true;
    button.textContent = "Analyzing...";

    try {

        const response = await fetch("/predict", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({ news: news })
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || "Prediction failed.");
        }

        document.getElementById("resultBadge").textContent = data.prediction;

        document.getElementById("resultTitle").textContent =
            data.prediction === "FAKE"
                ? "Potentially Misleading News"
                : "Predicted as Real";

        document.getElementById("resultMessage").textContent = data.message;

        // Confidence score
        const confidence = Number(data.confidence);

        document.getElementById("confidenceValue").textContent =
            confidence.toFixed(2) + "%";

        const confidenceBar = document.getElementById("confidenceBar");

        confidenceBar.style.width = "0%";

        requestAnimationFrame(() => {
            confidenceBar.style.width = confidence + "%";
        });

        // Result theme
        result.classList.remove("fake-result", "real-result");

        if (data.prediction === "FAKE") {
            result.classList.add("fake-result");
            document.getElementById("resultIcon").textContent = "⚠";
        } else {
            result.classList.add("real-result");
            document.getElementById("resultIcon").textContent = "✓";
        }

        result.classList.remove("hidden");

        // Refresh dashboard and history
        await Promise.all([
            loadDashboard(),
            loadHistory()
        ]);

    } catch (error) {

        alert(error.message);

    } finally {

        loading.classList.add("hidden");
        button.disabled = false;
        button.textContent = "Analyze Article →";

    }
}


// Load dashboard statistics
async function loadDashboard() {

    try {

        const response = await fetch("/dashboard-stats");

        if (!response.ok) {
            throw new Error("Unable to load dashboard.");
        }

        const data = await response.json();

        document.getElementById("totalCount").textContent = data.total;
        document.getElementById("fakeCount").textContent = data.fake;
        document.getElementById("realCount").textContent = data.real;

    } catch (error) {

        console.error(error);

    }
}


// Load prediction history
async function loadHistory() {

    const historyList = document.getElementById("historyList");

    try {

        const response = await fetch("/history");

        if (!response.ok) {
            throw new Error("Unable to load history.");
        }

        const data = await response.json();

        if (data.length === 0) {
            historyList.innerHTML =
                '<p class="empty-history">No predictions yet. Analyze your first article!</p>';
            return;
        }

        historyList.innerHTML = "";

        data.forEach(item => {

            const row = document.createElement("div");
            row.className = "history-row";

            const news = document.createElement("div");
            news.className = "history-news";

            news.textContent = item.news.length > 100
                ? item.news.substring(0, 100) + "..."
                : item.news;

            const prediction = document.createElement("div");
            const badge = document.createElement("span");

            badge.className = item.prediction === "FAKE"
                ? "history-badge fake"
                : "history-badge real";

            badge.textContent = item.prediction;
            prediction.appendChild(badge);

            const confidence = document.createElement("div");

            confidence.textContent =
                Number(item.confidence).toFixed(2) + "%";

            const date = document.createElement("div");
            date.className = "history-date";
            date.textContent = item.created_at;

            row.append(news, prediction, confidence, date);
            historyList.appendChild(row);

        });

    } catch (error) {

        historyList.innerHTML =
            '<p class="empty-history">Unable to load prediction history.</p>';

        console.error(error);

    }
}


// MODEL EVALUATION
async function loadEvaluation() {

    try {

        const response = await fetch("/evaluation");

        if (!response.ok) {
            throw new Error("Unable to load evaluation data.");
        }

        const data = await response.json();

        // Metric cards
        document.getElementById("accuracyValue").textContent =
            data.accuracy + "%";

        document.getElementById("precisionValue").textContent =
            data.fake_precision + "%";

        document.getElementById("recallValue").textContent =
            data.fake_recall + "%";

        document.getElementById("f1Value").textContent =
            data.fake_f1_score + "%";


        // Chart values
        document.getElementById("accuracyChartValue").textContent =
            data.accuracy + "%";

        document.getElementById("precisionChartValue").textContent =
            data.fake_precision + "%";

        document.getElementById("recallChartValue").textContent =
            data.fake_recall + "%";

        document.getElementById("f1ChartValue").textContent =
            data.fake_f1_score + "%";


        // Vertical chart bars
        document.getElementById("accuracyBar").style.height =
            data.accuracy + "%";

        document.getElementById("precisionBar").style.height =
            data.fake_precision + "%";

        document.getElementById("recallBar").style.height =
            data.fake_recall + "%";

        document.getElementById("f1Bar").style.height =
            data.fake_f1_score + "%";


        // Confusion matrix
        document.getElementById("cm00").textContent =
            data.confusion_matrix[0][0];

        document.getElementById("cm01").textContent =
            data.confusion_matrix[0][1];

        document.getElementById("cm10").textContent =
            data.confusion_matrix[1][0];

        document.getElementById("cm11").textContent =
            data.confusion_matrix[1][1];


        // Training time
        document.getElementById("trainingTime").textContent =
            data.training_time;

    } catch (error) {

        console.error("Evaluation Error:", error);

    }
}


// Load all data when website opens
document.addEventListener("DOMContentLoaded", function () {

    loadDashboard();
    loadHistory();
    loadEvaluation();

});
