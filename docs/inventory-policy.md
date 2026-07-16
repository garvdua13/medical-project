# Inventory Optimization Policy

## Objective

Reduce medical stockouts by converting historical demand into practical reorder recommendations.

## Assumptions

| Parameter | Value |
|:--|:--|
| Service level z-score | 1.65 |
| Lead time | 14 days |
| Holding cost rate | 25.0% |
| Ordering cost | $500 |

## Formulas

```text
Average Daily Demand = Total Demand / Active Days
Safety Stock = z-score * demand standard deviation * sqrt(lead time)
Reorder Point = lead-time demand + safety stock
EOQ = sqrt((2 * annual demand * ordering cost) / holding cost)
```

## ABC Classification

- A items: medicines contributing up to 80% of revenue.
- B items: medicines contributing the next 15% of revenue.
- C items: remaining lower-revenue medicines.

## Operational Use

Prioritize high-risk A items for replenishment review. The current stock field is estimated because actual stock-on-hand is not present in the dataset; replace it with real inventory balances for production use.
