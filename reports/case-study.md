# Medical Inventory Optimization Case Study

## Business Problem

Hospitals and pharmacies risk losing sales and patient trust when essential medicines are unavailable. This project builds a demand forecasting and inventory decision-support workflow to reduce shortage risk.

## Approach

1. Recover and clean transaction-level medicine sales data.
2. Anonymize patient identifiers.
3. Build daily and monthly demand aggregates.
4. Evaluate forecasting models with chronological validation.
5. Create ABC inventory segmentation.
6. Calculate safety stock, reorder point, EOQ, and risk level by medicine.
7. Deliver a Streamlit dashboard for decision-makers.

## Impact

The project converts **14,192 transactions** into replenishment recommendations for **752 medicines**. It highlights high-risk medicines, top revenue drivers, expected near-term demand, and the operational rules needed to reduce stockouts.

## Best Forecasting Model

**Linear lag regression** is selected with validation WAPE of **40.2%**.

## Top Business Finding

The highest-revenue medicine is **HUMAN ALBUMIN 25% INJ**, and the top category is **ANTI-INFECTIVES**.
