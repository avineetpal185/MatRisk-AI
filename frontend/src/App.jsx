import { useState } from "react";
import "./App.css";

function App() {
  // ================= DS-1 =================

  const [bandGap, setBandGap] = useState("");
  const [density, setDensity] = useState("");
  const [bulkModulus, setBulkModulus] = useState("");
  const [prediction, setPrediction] = useState("");

  // ================= DS-3 =================

  const [age, setAge] = useState("");
  const [designLife, setDesignLife] = useState("");
  const [corrosionRate, setCorrosionRate] = useState("");
  const [conditionRating, setConditionRating] = useState("");
  const [adt, setAdt] = useState("");
  const [deckArea, setDeckArea] = useState("");
  const [tensileStrength, setTensileStrength] = useState("");
  const [yieldStrength, setYieldStrength] = useState("");
  const [originalThickness, setOriginalThickness] = useState("");
  const [remainingThickness, setRemainingThickness] = useState("");
  const [fatigueCycles, setFatigueCycles] = useState("");
  const [replacementCost, setReplacementCost] = useState("");
  const [loanOutstanding, setLoanOutstanding] = useState("");
  const [insurancePremium, setInsurancePremium] = useState("");

  const [infrastructurePrediction, setInfrastructurePrediction] =
    useState("");

  // ================= DS-6 =================

  const [failureAge, setFailureAge] = useState("");
  const [failureCorrosionRate, setFailureCorrosionRate] = useState("");
  const [replacementValue, setReplacementValue] = useState("");
  const [repairCost, setRepairCost] = useState("");
  const [lossRatio, setLossRatio] = useState("");
  const [warningLead, setWarningLead] = useState("");
  const [failurePrediction, setFailurePrediction] = useState("");

  // ================= DS-2 + DS-4 =================

  const [commodityOpen, setCommodityOpen] = useState("");
  const [commodityHigh, setCommodityHigh] = useState("");
  const [commodityLow, setCommodityLow] = useState("");
  const [commodityClose, setCommodityClose] = useState("");
  const [commodityVolume, setCommodityVolume] = useState("");
  const [commodityDailyReturn, setCommodityDailyReturn] = useState("");
  const [commodityReturn5d, setCommodityReturn5d] = useState("");
  const [commodityReturn21d, setCommodityReturn21d] = useState("");
  const [commodityVol5d, setCommodityVol5d] = useState("");
  const [commodityVol21d, setCommodityVol21d] = useState("");
  const [commodityVol63d, setCommodityVol63d] = useState("");
  const [commoditySma21, setCommoditySma21] = useState("");
  const [commoditySma63, setCommoditySma63] = useState("");
  const [commodityBollUpper, setCommodityBollUpper] = useState("");
  const [commodityBollLower, setCommodityBollLower] = useState("");
  const [commodityBollZ, setCommodityBollZ] = useState("");
  const [commodityRsi, setCommodityRsi] = useState("");
  const [commodityMacd, setCommodityMacd] = useState("");
  const [commodityMacdSignal, setCommodityMacdSignal] = useState("");
  const [commodityMomentum10d, setCommodityMomentum10d] = useState("");
  const [commodityMomentum21d, setCommodityMomentum21d] = useState("");
  const [commodityTermSpread, setCommodityTermSpread] = useState("");
  const [commodityMqi, setCommodityMqi] = useState("");
  const [commoditySupply, setCommoditySupply] = useState("");
  const [commoditySubstitution, setCommoditySubstitution] = useState("");
  const [commodityGreenPremium, setCommodityGreenPremium] = useState("");
  const [commodityCarbonVirgin, setCommodityCarbonVirgin] = useState("");
  const [commodityCarbonRecycled, setCommodityCarbonRecycled] = useState("");
  const [commodityHerfindahl, setCommodityHerfindahl] = useState("");
  const [commodityMqi5d, setCommodityMqi5d] = useState("");
  const [commodityMqi21d, setCommodityMqi21d] = useState("");
  const [commodityMqi63d, setCommodityMqi63d] = useState("");

  const [commodityPrediction, setCommodityPrediction] = useState("");

  // ================= DS-5 =================

  const [element, setElement] = useState("");
  const [elementPrice, setElementPrice] = useState("");
  const [elementBasePrice, setElementBasePrice] = useState("");
  const [elementMonthlyReturn, setElementMonthlyReturn] = useState("");
  const [elementLag1, setElementLag1] = useState("");
  const [elementLag3, setElementLag3] = useState("");
  const [elementLag6, setElementLag6] = useState("");
  const [elementMean3, setElementMean3] = useState("");
  const [elementMean6, setElementMean6] = useState("");

  const [elementPrediction, setElementPrediction] = useState("");

  // ================= DS-1 PREDICTION =================

  const handlePredict = async () => {
    try {
      const response = await fetch(
        "http://127.0.0.1:8000/predict",
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
          },
          body: JSON.stringify({
            band_gap_eV: Number(bandGap),
            density_g_cm3: Number(density),
            bulk_modulus_GPa: Number(bulkModulus),
          }),
        }
      );

      const data = await response.json();

      setPrediction(data.prediction);
    } catch (error) {
      console.error(error);
      setPrediction("Error connecting to backend!");
    }
  };

  // ================= DS-3 PREDICTION =================

  const handleInfrastructurePredict = async () => {
    try {
      const response = await fetch(
        "http://127.0.0.1:8000/predict-infrastructure",
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
          },
          body: JSON.stringify({
            age_years: Number(age),
            design_life_years: Number(designLife),
            corrosion_rate_mm_yr: Number(corrosionRate),
            condition_rating: Number(conditionRating),
            adt: Number(adt),
            deck_area_sqft: Number(deckArea),
            tensile_strength_MPa: Number(tensileStrength),
            yield_strength_MPa: Number(yieldStrength),
            original_thickness_mm: Number(originalThickness),
            remaining_thickness_mm: Number(remainingThickness),
            fatigue_cycles_millions: Number(fatigueCycles),
            replacement_cost_M: Number(replacementCost),
            loan_outstanding_M: Number(loanOutstanding),
            insurance_premium_K_yr: Number(insurancePremium),
          }),
        }
      );

      const data = await response.json();

      setInfrastructurePrediction(data.prediction);
    } catch (error) {
      console.error(error);
      setInfrastructurePrediction(
        "Error connecting to backend!"
      );
    }
  };

  // ================= DS-6 PREDICTION =================

  const handleFailurePredict = async () => {
    try {
      const response = await fetch(
        "http://127.0.0.1:8000/predict-failure",
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
          },
          body: JSON.stringify({
            age_at_event_years: Number(failureAge),
            corrosion_rate_mm_yr: Number(failureCorrosionRate),
            replacement_value_USD: Number(replacementValue),
            repair_cost_USD: Number(repairCost),
            loss_ratio: Number(lossRatio),
            warning_lead_months: Number(warningLead),
          }),
        }
      );

      const data = await response.json();

      setFailurePrediction(data.prediction);
    } catch (error) {
      console.error(error);
      setFailurePrediction(
        "Error connecting to backend!"
      );
    }
  };

  // ================= DS-2 + DS-4 PREDICTION =================

  const handleCommodityPredict = async () => {
    try {
      const response = await fetch(
        "http://127.0.0.1:8000/predict-commodity",
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
          },
          body: JSON.stringify({
            open: Number(commodityOpen),
            high: Number(commodityHigh),
            low: Number(commodityLow),
            close: Number(commodityClose),
            volume: Number(commodityVolume),
            daily_return: Number(commodityDailyReturn),
            return_5d: Number(commodityReturn5d),
            return_21d: Number(commodityReturn21d),
            volatility_5d_ann: Number(commodityVol5d),
            volatility_21d_ann: Number(commodityVol21d),
            volatility_63d_ann: Number(commodityVol63d),
            sma_21: Number(commoditySma21),
            sma_63: Number(commoditySma63),
            bollinger_upper: Number(commodityBollUpper),
            bollinger_lower: Number(commodityBollLower),
            bollinger_z: Number(commodityBollZ),
            rsi_14: Number(commodityRsi),
            macd: Number(commodityMacd),
            macd_signal: Number(commodityMacdSignal),
            momentum_10d: Number(commodityMomentum10d),
            momentum_21d: Number(commodityMomentum21d),
            term_spread: Number(commodityTermSpread),
            mqi: Number(commodityMqi),
            supply_disruption_prob: Number(commoditySupply),
            substitution_elasticity: Number(commoditySubstitution),
            green_premium_per_kg: Number(commodityGreenPremium),
            carbon_intensity_virgin: Number(commodityCarbonVirgin),
            carbon_intensity_recycled: Number(commodityCarbonRecycled),
            herfindahl_index: Number(commodityHerfindahl),
            mqi_5d_trend: Number(commodityMqi5d),
            mqi_21d_trend: Number(commodityMqi21d),
            mqi_63d_trend: Number(commodityMqi63d),
          }),
        }
      );

      const data = await response.json();

      setCommodityPrediction(data.prediction);
    } catch (error) {
      console.error(error);
      setCommodityPrediction("Error connecting to backend!");
    }
  };

  // ================= DS-5 PREDICTION =================

  const handleElementPricePredict = async () => {
    try {
      const response = await fetch(
        "http://127.0.0.1:8000/predict-element-price",
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
          },
          body: JSON.stringify({
            element: element,
            price_usd_per_kg: Number(elementPrice),
            base_price: Number(elementBasePrice),
            monthly_return: Number(elementMonthlyReturn),
            return_lag_1: Number(elementLag1),
            return_lag_3: Number(elementLag3),
            return_lag_6: Number(elementLag6),
            return_mean_3: Number(elementMean3),
            return_mean_6: Number(elementMean6),
          }),
        }
      );

      const data = await response.json();

      setElementPrediction(data.prediction);
    } catch (error) {
      console.error(error);
      setElementPrediction("Error connecting to backend!");
    }
  };

  return (
    <div className="app-container">

      <div className="header">
        <h1>MatRisk AI</h1>
        <p>AI-Powered Material & Infrastructure Risk Prediction</p>
      </div>

      {/* ================= DS-1 ================= */}

      <div className="prediction-section">

        <h2>Material Stability Prediction</h2>

        <input
          type="number"
          placeholder="Band Gap"
          value={bandGap}
          onChange={(e) => setBandGap(e.target.value)}
        />

        <br /><br />

        <input
          type="number"
          placeholder="Density"
          value={density}
          onChange={(e) => setDensity(e.target.value)}
        />

        <br /><br />

        <input
          type="number"
          placeholder="Bulk Modulus"
          value={bulkModulus}
          onChange={(e) => setBulkModulus(e.target.value)}
        />

        <br /><br />

        <button onClick={handlePredict}>
          Predict Material Stability
        </button>

        <h3>Prediction: {prediction}</h3>

      </div>

      <hr />

      {/* ================= DS-3 ================= */}

      <div className="prediction-section">

        <h2>Infrastructure Risk Prediction</h2>

        <input
          type="number"
          placeholder="Age (years)"
          value={age}
          onChange={(e) => setAge(e.target.value)}
        />

        <br /><br />

        <input
          type="number"
          placeholder="Design Life (years)"
          value={designLife}
          onChange={(e) => setDesignLife(e.target.value)}
        />

        <br /><br />

        <input
          type="number"
          step="any"
          placeholder="Corrosion Rate (mm/yr)"
          value={corrosionRate}
          onChange={(e) => setCorrosionRate(e.target.value)}
        />

        <br /><br />

        <input
          type="number"
          placeholder="Condition Rating"
          value={conditionRating}
          onChange={(e) => setConditionRating(e.target.value)}
        />

        <br /><br />

        <input
          type="number"
          placeholder="ADT"
          value={adt}
          onChange={(e) => setAdt(e.target.value)}
        />

        <br /><br />

        <input
          type="number"
          placeholder="Deck Area (sqft)"
          value={deckArea}
          onChange={(e) => setDeckArea(e.target.value)}
        />

        <br /><br />

        <input
          type="number"
          placeholder="Tensile Strength (MPa)"
          value={tensileStrength}
          onChange={(e) => setTensileStrength(e.target.value)}
        />

        <br /><br />

        <input
          type="number"
          placeholder="Yield Strength (MPa)"
          value={yieldStrength}
          onChange={(e) => setYieldStrength(e.target.value)}
        />

        <br /><br />

        <input
          type="number"
          step="any"
          placeholder="Original Thickness (mm)"
          value={originalThickness}
          onChange={(e) => setOriginalThickness(e.target.value)}
        />

        <br /><br />

        <input
          type="number"
          step="any"
          placeholder="Remaining Thickness (mm)"
          value={remainingThickness}
          onChange={(e) => setRemainingThickness(e.target.value)}
        />

        <br /><br />

        <input
          type="number"
          step="any"
          placeholder="Fatigue Cycles (millions)"
          value={fatigueCycles}
          onChange={(e) => setFatigueCycles(e.target.value)}
        />

        <br /><br />

        <input
          type="number"
          step="any"
          placeholder="Replacement Cost (M)"
          value={replacementCost}
          onChange={(e) => setReplacementCost(e.target.value)}
        />

        <br /><br />

        <input
          type="number"
          step="any"
          placeholder="Loan Outstanding (M)"
          value={loanOutstanding}
          onChange={(e) => setLoanOutstanding(e.target.value)}
        />

        <br /><br />

        <input
          type="number"
          step="any"
          placeholder="Insurance Premium (K/yr)"
          value={insurancePremium}
          onChange={(e) => setInsurancePremium(e.target.value)}
        />

        <br /><br />

        <button onClick={handleInfrastructurePredict}>
          Predict Infrastructure Risk
        </button>

        <h3>
          Prediction: {infrastructurePrediction}
        </h3>

      </div>

      <hr />

      {/* ================= DS-2 + DS-4 ================= */}

      <div className="prediction-section">

        <h2>Commodity Price Prediction</h2>

        <input
          type="number"
          placeholder="Open"
          value={commodityOpen}
          onChange={(e) => setCommodityOpen(e.target.value)}
        />

        <br /><br />

        <input
          type="number"
          placeholder="High"
          value={commodityHigh}
          onChange={(e) => setCommodityHigh(e.target.value)}
        />

        <br /><br />

        <input
          type="number"
          placeholder="Low"
          value={commodityLow}
          onChange={(e) => setCommodityLow(e.target.value)}
        />

        <br /><br />

        <input
          type="number"
          placeholder="Close"
          value={commodityClose}
          onChange={(e) => setCommodityClose(e.target.value)}
        />

        <br /><br />

        <input
          type="number"
          placeholder="Volume"
          value={commodityVolume}
          onChange={(e) => setCommodityVolume(e.target.value)}
        />

        <br /><br />

        <input
          type="number"
          step="any"
          placeholder="Daily Return"
          value={commodityDailyReturn}
          onChange={(e) => setCommodityDailyReturn(e.target.value)}
        />

        <br /><br />

        <input
          type="number"
          step="any"
          placeholder="Return 5d"
          value={commodityReturn5d}
          onChange={(e) => setCommodityReturn5d(e.target.value)}
        />

        <br /><br />

        <input
          type="number"
          step="any"
          placeholder="Return 21d"
          value={commodityReturn21d}
          onChange={(e) => setCommodityReturn21d(e.target.value)}
        />

        <br /><br />

        <input
          type="number"
          step="any"
          placeholder="Volatility 5d"
          value={commodityVol5d}
          onChange={(e) => setCommodityVol5d(e.target.value)}
        />

        <br /><br />

        <input
          type="number"
          step="any"
          placeholder="Volatility 21d"
          value={commodityVol21d}
          onChange={(e) => setCommodityVol21d(e.target.value)}
        />

        <br /><br />

        <input
          type="number"
          step="any"
          placeholder="Volatility 63d"
          value={commodityVol63d}
          onChange={(e) => setCommodityVol63d(e.target.value)}
        />

        <br /><br />

        <input
          type="number"
          placeholder="SMA 21"
          value={commoditySma21}
          onChange={(e) => setCommoditySma21(e.target.value)}
        />

        <br /><br />

        <input
          type="number"
          placeholder="SMA 63"
          value={commoditySma63}
          onChange={(e) => setCommoditySma63(e.target.value)}
        />

        <br /><br />

        <input
          type="number"
          step="any"
          placeholder="Bollinger Upper"
          value={commodityBollUpper}
          onChange={(e) => setCommodityBollUpper(e.target.value)}
        />

        <br /><br />

        <input
          type="number"
          step="any"
          placeholder="Bollinger Lower"
          value={commodityBollLower}
          onChange={(e) => setCommodityBollLower(e.target.value)}
        />

        <br /><br />

        <input
          type="number"
          step="any"
          placeholder="Bollinger Z"
          value={commodityBollZ}
          onChange={(e) => setCommodityBollZ(e.target.value)}
        />

        <br /><br />

        <input
          type="number"
          placeholder="RSI 14"
          value={commodityRsi}
          onChange={(e) => setCommodityRsi(e.target.value)}
        />

        <br /><br />

        <input
          type="number"
          step="any"
          placeholder="MACD"
          value={commodityMacd}
          onChange={(e) => setCommodityMacd(e.target.value)}
        />

        <br /><br />

        <input
          type="number"
          step="any"
          placeholder="MACD Signal"
          value={commodityMacdSignal}
          onChange={(e) => setCommodityMacdSignal(e.target.value)}
        />

        <br /><br />

        <input
          type="number"
          step="any"
          placeholder="Momentum 10d"
          value={commodityMomentum10d}
          onChange={(e) => setCommodityMomentum10d(e.target.value)}
        />

        <br /><br />

        <input
          type="number"
          step="any"
          placeholder="Momentum 21d"
          value={commodityMomentum21d}
          onChange={(e) => setCommodityMomentum21d(e.target.value)}
        />

        <br /><br />

        <input
          type="number"
          step="any"
          placeholder="Term Spread"
          value={commodityTermSpread}
          onChange={(e) => setCommodityTermSpread(e.target.value)}
        />

        <br /><br />

        <input
          type="number"
          step="any"
          placeholder="MQI"
          value={commodityMqi}
          onChange={(e) => setCommodityMqi(e.target.value)}
        />

        <br /><br />

        <input
          type="number"
          step="any"
          placeholder="Supply Disruption Probability"
          value={commoditySupply}
          onChange={(e) => setCommoditySupply(e.target.value)}
        />

        <br /><br />

        <input
          type="number"
          step="any"
          placeholder="Substitution Elasticity"
          value={commoditySubstitution}
          onChange={(e) => setCommoditySubstitution(e.target.value)}
        />

        <br /><br />

        <input
          type="number"
          step="any"
          placeholder="Green Premium"
          value={commodityGreenPremium}
          onChange={(e) => setCommodityGreenPremium(e.target.value)}
        />

        <br /><br />

        <input
          type="number"
          step="any"
          placeholder="Carbon Intensity Virgin"
          value={commodityCarbonVirgin}
          onChange={(e) => setCommodityCarbonVirgin(e.target.value)}
        />

        <br /><br />

        <input
          type="number"
          step="any"
          placeholder="Carbon Intensity Recycled"
          value={commodityCarbonRecycled}
          onChange={(e) => setCommodityCarbonRecycled(e.target.value)}
        />

        <br /><br />

        <input
          type="number"
          step="any"
          placeholder="Herfindahl Index"
          value={commodityHerfindahl}
          onChange={(e) => setCommodityHerfindahl(e.target.value)}
        />

        <br /><br />

        <input
          type="number"
          step="any"
          placeholder="MQI 5d Trend"
          value={commodityMqi5d}
          onChange={(e) => setCommodityMqi5d(e.target.value)}
        />

        <br /><br />

        <input
          type="number"
          step="any"
          placeholder="MQI 21d Trend"
          value={commodityMqi21d}
          onChange={(e) => setCommodityMqi21d(e.target.value)}
        />

        <br /><br />

        <input
          type="number"
          step="any"
          placeholder="MQI 63d Trend"
          value={commodityMqi63d}
          onChange={(e) => setCommodityMqi63d(e.target.value)}
        />

        <br /><br />

        <button onClick={handleCommodityPredict}>
          Predict Commodity Price
        </button>

        <h3>Prediction: {commodityPrediction}</h3>

      </div>

      <hr />

      {/* ================= DS-5 ================= */}

      <div className="prediction-section">

        <h2>Element Price Prediction</h2>

        <input
          type="text"
          placeholder="Element (e.g. Ag)"
          value={element}
          onChange={(e) => setElement(e.target.value)}
        />

        <br /><br />

        <input
          type="number"
          step="any"
          placeholder="Price (USD/kg)"
          value={elementPrice}
          onChange={(e) => setElementPrice(e.target.value)}
        />

        <br /><br />

        <input
          type="number"
          step="any"
          placeholder="Base Price"
          value={elementBasePrice}
          onChange={(e) => setElementBasePrice(e.target.value)}
        />

        <br /><br />

        <input
          type="number"
          step="any"
          placeholder="Monthly Return"
          value={elementMonthlyReturn}
          onChange={(e) => setElementMonthlyReturn(e.target.value)}
        />

        <br /><br />

        <input
          type="number"
          step="any"
          placeholder="Return Lag 1"
          value={elementLag1}
          onChange={(e) => setElementLag1(e.target.value)}
        />

        <br /><br />

        <input
          type="number"
          step="any"
          placeholder="Return Lag 3"
          value={elementLag3}
          onChange={(e) => setElementLag3(e.target.value)}
        />

        <br /><br />

        <input
          type="number"
          step="any"
          placeholder="Return Lag 6"
          value={elementLag6}
          onChange={(e) => setElementLag6(e.target.value)}
        />

        <br /><br />

        <input
          type="number"
          step="any"
          placeholder="Return Mean 3"
          value={elementMean3}
          onChange={(e) => setElementMean3(e.target.value)}
        />

        <br /><br />

        <input
          type="number"
          step="any"
          placeholder="Return Mean 6"
          value={elementMean6}
          onChange={(e) => setElementMean6(e.target.value)}
        />

        <br /><br />

        <button onClick={handleElementPricePredict}>
          Predict Element Price
        </button>

        <h3>
          Prediction: {elementPrediction}
        </h3>

      </div>

      <hr />

      {/* ================= DS-6 ================= */}

      <div className="prediction-section">

        <h2>Historical Failure Prediction</h2>

        <input
          type="number"
          placeholder="Age at Event (years)"
          value={failureAge}
          onChange={(e) => setFailureAge(e.target.value)}
        />

        <br /><br />

        <input
          type="number"
          step="any"
          placeholder="Corrosion Rate (mm/yr)"
          value={failureCorrosionRate}
          onChange={(e) =>
            setFailureCorrosionRate(e.target.value)
          }
        />

        <br /><br />

        <input
          type="number"
          placeholder="Replacement Value (USD)"
          value={replacementValue}
          onChange={(e) => setReplacementValue(e.target.value)}
        />

        <br /><br />

        <input
          type="number"
          placeholder="Repair Cost (USD)"
          value={repairCost}
          onChange={(e) => setRepairCost(e.target.value)}
        />

        <br /><br />

        <input
          type="number"
          step="any"
          placeholder="Loss Ratio"
          value={lossRatio}
          onChange={(e) => setLossRatio(e.target.value)}
        />

        <br /><br />

        <input
          type="number"
          placeholder="Warning Lead (months)"
          value={warningLead}
          onChange={(e) => setWarningLead(e.target.value)}
        />

        <br /><br />

        <button onClick={handleFailurePredict}>
          Predict Historical Failure
        </button>

        <h3>
          Prediction: {failurePrediction}
        </h3>

      </div>

    </div>
  );
}

export default App;