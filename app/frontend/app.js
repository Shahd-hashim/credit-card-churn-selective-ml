const PRESETS = {
  low: {
    Customer_Age: 65,
    Gender: "M",
    Dependent_count: 0,
    Education_Level: "Uneducated",
    Marital_Status: "Single",
    Income_Category: "Less than $40K",
    Card_Category: "Blue",
    Months_on_book: 56,
    Total_Relationship_Count: 4,
    Months_Inactive_12_mon: 2,
    Contacts_Count_12_mon: 2,
    Credit_Limit: 3226.0,
    Total_Revolving_Bal: 2073,
    Total_Amt_Chng_Q4_Q1: 1.035,
    Total_Trans_Amt: 3250,
    Total_Trans_Ct: 70,
    Total_Ct_Chng_Q4_Q1: 0.591,
    Avg_Utilization_Ratio: 0.643,
  },
  high: {
    Customer_Age: 39,
    Gender: "M",
    Dependent_count: 2,
    Education_Level: "Unknown",
    Marital_Status: "Married",
    Income_Category: "$120K +",
    Card_Category: "Blue",
    Months_on_book: 36,
    Total_Relationship_Count: 6,
    Months_Inactive_12_mon: 3,
    Contacts_Count_12_mon: 3,
    Credit_Limit: 34516.0,
    Total_Revolving_Bal: 2517,
    Total_Amt_Chng_Q4_Q1: 1.052,
    Total_Trans_Amt: 7866,
    Total_Trans_Ct: 63,
    Total_Ct_Chng_Q4_Q1: 0.75,
    Avg_Utilization_Ratio: 0.073,
  },
  borderline: {
    Customer_Age: 55,
    Gender: "M",
    Dependent_count: 2,
    Education_Level: "College",
    Marital_Status: "Single",
    Income_Category: "$120K +",
    Card_Category: "Silver",
    Months_on_book: 42,
    Total_Relationship_Count: 2,
    Months_Inactive_12_mon: 3,
    Contacts_Count_12_mon: 2,
    Credit_Limit: 34516.0,
    Total_Revolving_Bal: 1527,
    Total_Amt_Chng_Q4_Q1: 0.526,
    Total_Trans_Amt: 1268,
    Total_Trans_Ct: 42,
    Total_Ct_Chng_Q4_Q1: 0.355,
    Avg_Utilization_Ratio: 0.044,
  },
};

const NUMERIC_FIELDS = [
  "Customer_Age",
  "Dependent_count",
  "Months_on_book",
  "Total_Relationship_Count",
  "Months_Inactive_12_mon",
  "Contacts_Count_12_mon",
  "Credit_Limit",
  "Total_Revolving_Bal",
  "Total_Amt_Chng_Q4_Q1",
  "Total_Trans_Amt",
  "Total_Trans_Ct",
  "Total_Ct_Chng_Q4_Q1",
  "Avg_Utilization_Ratio",
];

const CATEGORICAL_FIELDS = [
  "Gender",
  "Education_Level",
  "Marital_Status",
  "Income_Category",
  "Card_Category",
];

const GROUP_FORM_FIELDS = {
  transaction_activity: [
    "Total_Trans_Amt",
    "Total_Trans_Ct",
    "Total_Amt_Chng_Q4_Q1",
    "Total_Ct_Chng_Q4_Q1",
  ],
  engagement: [
    "Months_Inactive_12_mon",
    "Contacts_Count_12_mon",
    "Total_Relationship_Count",
  ],
  credit_utilization: [
    "Credit_Limit",
    "Total_Revolving_Bal",
    "Avg_Utilization_Ratio",
  ],
  available_credit_field_only: [],
};

let currentMode = "standard";

const apiBaseUrlInput = document.getElementById("apiBaseUrl");
const healthBadge = document.getElementById("healthBadge");
const docsLink = document.getElementById("docsLink");
const churnForm = document.getElementById("churnForm");
const predictBtn = document.getElementById("predictBtn");
const resetBtn = document.getElementById("resetBtn");

const modeStandardBtn = document.getElementById("modeStandardBtn");
const modeSelectiveBtn = document.getElementById("modeSelectiveBtn");
const modeDescription = document.getElementById("modeDescription");
const selectivePanel = document.getElementById("selectivePanel");

const resultPlaceholder = document.getElementById("resultPlaceholder");
const errorBox = document.getElementById("errorBox");
const errorTitle = document.getElementById("errorTitle");
const errorList = document.getElementById("errorList");
const resultContent = document.getElementById("resultContent");
const classBanner = document.getElementById("classBanner");
const predictedClassEl = document.getElementById("predictedClass");
const churnProbabilityEl = document.getElementById("churnProbability");
const confidenceValueEl = document.getElementById("confidenceValue");
const thresholdValueEl = document.getElementById("thresholdValue");
const riskLevelEl = document.getElementById("riskLevel");

const selectiveResultContent = document.getElementById("selectiveResultContent");
const selectiveBanner = document.getElementById("selectiveBanner");
const selectiveDecisionTag = document.getElementById("selectiveDecisionTag");
const selectivePredictedClass = document.getElementById("selectivePredictedClass");
const selectiveReason = document.getElementById("selectiveReason");
const depRiskScore = document.getElementById("depRiskScore");
const depCutoff = document.getElementById("depCutoff");
const selChurnProb = document.getElementById("selChurnProb");
const selConfidence = document.getElementById("selConfidence");
const selUncertainty = document.getElementById("selUncertainty");
const breakdownWrap = document.getElementById("breakdownWrap");
const breakdownBody = document.getElementById("breakdownBody");
const pilotNote = document.getElementById("pilotNote");

function getApiBaseUrl() {
  return apiBaseUrlInput.value.trim().replace(/\/+$/, "");
}

function updateDocsLink() {
  docsLink.href = `${getApiBaseUrl()}/docs`;
}

function applyPreset(key) {
  const preset = PRESETS[key];
  if (!preset) return;
  for (const [field, value] of Object.entries(preset)) {
    const el = document.getElementById(field);
    if (el) el.value = String(value);
  }
  hideError();
}

function hideError() {
  errorBox.classList.add("hidden");
  errorList.innerHTML = "";
}

function showErrors(title, messages) {
  resultPlaceholder.classList.add("hidden");
  resultContent.classList.add("hidden");
  selectiveResultContent.classList.add("hidden");
  errorTitle.textContent = title;
  errorList.innerHTML = "";
  for (const msg of messages) {
    const li = document.createElement("li");
    li.textContent = msg;
    errorList.appendChild(li);
  }
  errorBox.classList.remove("hidden");
}

function showPrediction(data) {
  hideError();
  resultPlaceholder.classList.add("hidden");
  selectiveResultContent.classList.add("hidden");
  resultContent.classList.remove("hidden");

  const isChurn = data.prediction === 1;
  classBanner.className = `class-banner ${isChurn ? "attrited" : "existing"}`;
  predictedClassEl.textContent = `${data.predicted_class} (class ${data.prediction})`;
  churnProbabilityEl.textContent = `${(data.churn_probability * 100).toFixed(2)}%`;
  confidenceValueEl.textContent = `${(data.confidence * 100).toFixed(2)}%`;
  thresholdValueEl.textContent = `${(data.threshold * 100).toFixed(2)}%`;
  riskLevelEl.textContent = data.risk_level;
}

function showSelectivePrediction(data) {
  hideError();
  resultPlaceholder.classList.add("hidden");
  resultContent.classList.add("hidden");
  selectiveResultContent.classList.remove("hidden");

  if (data.should_defer) {
    selectiveBanner.className = "class-banner deferred";
    selectiveDecisionTag.textContent = "Decision: DEFER";
    selectivePredictedClass.textContent = data.predicted_class;
  } else {
    const isChurn = data.prediction === 1;
    selectiveBanner.className = `class-banner ${isChurn ? "attrited" : "existing"}`;
    selectiveDecisionTag.textContent = "Decision: ACCEPT";
    selectivePredictedClass.textContent = `${data.predicted_class} (class ${data.prediction})`;
  }

  selectiveReason.textContent = data.reason;
  depRiskScore.textContent = data.dependency_risk_score.toFixed(6);
  depCutoff.textContent = data.deferral_cutoff.toFixed(6);
  selChurnProb.textContent = `${(data.churn_probability * 100).toFixed(2)}%`;
  selConfidence.textContent = `${(data.confidence * 100).toFixed(2)}%`;
  selUncertainty.textContent = data.model_uncertainty.toFixed(6);

  breakdownBody.innerHTML = "";
  if (Array.isArray(data.group_breakdown) && data.group_breakdown.length > 0) {
    for (const item of data.group_breakdown) {
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td><code>${item.group}</code></td>
        <td>${item.oof_predictive_loss.toFixed(4)}</td>
        <td>${(item.correlation_recoverability_proxy * 100).toFixed(1)}%</td>
        <td>${item.irrecoverable_loss_score.toFixed(4)}</td>
      `;
      breakdownBody.appendChild(tr);
    }
    breakdownWrap.classList.remove("hidden");
  } else {
    breakdownWrap.classList.add("hidden");
  }

  pilotNote.textContent = data.pilot_note;
}

function getSelectedMissingGroups() {
  return Array.from(document.querySelectorAll('input[name="missing_group"]:checked')).map(
    (el) => el.value
  );
}

function updateMaskedFieldVisuals() {
  const maskedSet = new Set();
  if (currentMode === "selective") {
    for (const g of getSelectedMissingGroups()) {
      for (const field of GROUP_FORM_FIELDS[g] || []) {
        maskedSet.add(field);
      }
    }
  }
  for (const field of NUMERIC_FIELDS) {
    const inputEl = document.getElementById(field);
    if (!inputEl) continue;
    const wrapper = inputEl.closest(".field");
    if (wrapper) {
      wrapper.classList.toggle("field-masked", maskedSet.has(field));
    }
  }
}

function setMode(mode) {
  currentMode = mode;
  const isSelective = mode === "selective";
  modeStandardBtn.classList.toggle("active", !isSelective);
  modeSelectiveBtn.classList.toggle("active", isSelective);
  modeStandardBtn.setAttribute("aria-selected", String(!isSelective));
  modeSelectiveBtn.setAttribute("aria-selected", String(isSelective));
  selectivePanel.classList.toggle("hidden", !isSelective);

  modeDescription.innerHTML = isSelective
    ? "Research-gap pilot: simulates missing behavioral groups and decides whether to <strong>Accept</strong> or <strong>Defer</strong> (<code>POST /predict/selective</code>)."
    : "Full-feature inference using the calibrated XGBoost model (<code>POST /predict</code>).";
  predictBtn.textContent = isSelective ? "Run Selective Prediction" : "Predict Churn";

  resultContent.classList.add("hidden");
  selectiveResultContent.classList.add("hidden");
  resultPlaceholder.classList.remove("hidden");
  hideError();
  updateMaskedFieldVisuals();
}

async function checkHealth() {
  updateDocsLink();
  healthBadge.className = "badge badge-loading";
  healthBadge.textContent = "Checking backend...";
  try {
    const response = await fetch(`${getApiBaseUrl()}/health`);
    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }
    const data = await response.json();
    healthBadge.className = "badge badge-ok";
    healthBadge.textContent = data.selective_model_loaded
      ? `Backend Online (XGBoost + Selective)`
      : `Backend Online (${data.n_features} features)`;
  } catch (err) {
    healthBadge.className = "badge badge-error";
    healthBadge.textContent = "Backend Offline";
  }
}

function buildPayload(isSelective = false) {
  const payload = {};
  const maskedSet = new Set();
  if (isSelective) {
    const groups = getSelectedMissingGroups();
    payload.missing_groups = groups;
    for (const g of groups) {
      for (const f of GROUP_FORM_FIELDS[g] || []) {
        maskedSet.add(f);
      }
    }
  }
  for (const field of CATEGORICAL_FIELDS) {
    payload[field] = document.getElementById(field).value;
  }
  for (const field of NUMERIC_FIELDS) {
    if (isSelective && maskedSet.has(field)) {
      payload[field] = null;
      continue;
    }
    const raw = document.getElementById(field).value.trim();
    if (raw === "") {
      payload[field] = null;
    } else {
      const parsed = Number(raw);
      payload[field] = Number.isNaN(parsed) ? raw : parsed;
    }
  }
  return payload;
}

document.querySelectorAll("[data-preset]").forEach((btn) => {
  btn.addEventListener("click", () => applyPreset(btn.dataset.preset));
});

document.querySelectorAll(".mode-btn").forEach((btn) => {
  btn.addEventListener("click", () => setMode(btn.dataset.mode));
});

document.querySelectorAll('input[name="missing_group"]').forEach((cb) => {
  cb.addEventListener("change", updateMaskedFieldVisuals);
});

resetBtn.addEventListener("click", () => {
  applyPreset("low");
  document.querySelectorAll('input[name="missing_group"]').forEach((cb) => {
    cb.checked = false;
  });
  updateMaskedFieldVisuals();
  resultContent.classList.add("hidden");
  selectiveResultContent.classList.add("hidden");
  resultPlaceholder.classList.remove("hidden");
  hideError();
});

apiBaseUrlInput.addEventListener("change", checkHealth);

churnForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  hideError();
  const isSelective = currentMode === "selective";
  predictBtn.disabled = true;
  predictBtn.textContent = "Predicting...";

  try {
    const endpoint = isSelective ? "/predict/selective" : "/predict";
    const response = await fetch(`${getApiBaseUrl()}${endpoint}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(buildPayload(isSelective)),
    });

    const data = await response.json();
    if (!response.ok) {
      if (Array.isArray(data.details) && data.details.length > 0) {
        const msgs = data.details.map((d) => `${d.field}: ${d.message}`);
        showErrors(data.error || "Invalid input", msgs);
      } else {
        showErrors("Prediction failed", [data.message || data.detail || `HTTP ${response.status}`]);
      }
      return;
    }

    if (isSelective) {
      showSelectivePrediction(data);
    } else {
      showPrediction(data);
    }
  } catch (err) {
    showErrors("Connection Error", [
      `Could not reach FastAPI backend at ${getApiBaseUrl()}. Make sure uvicorn is running.`,
    ]);
  } finally {
    predictBtn.disabled = false;
    predictBtn.textContent = isSelective ? "Run Selective Prediction" : "Predict Churn";
  }
});

applyPreset("low");
setMode("standard");
checkHealth();
