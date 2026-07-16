# Business Insights

## Executive Takeaways

- The cleaned dataset contains **14,192 transactions** from **2022-01-01 to 2022-12-31**.
- Total revenue is **$3.32M** with estimated gross profit of **$1.55M**.
- The top medicine by revenue is **HUMAN ALBUMIN 25% INJ**.
- The leading category is **ANTI-INFECTIVES**.
- The selected forecasting model is **Linear lag regression** with validation WAPE of **40.2%**.
- The inventory policy flags **263 medicines** as high stockout-risk under the current stock proxy.

## Top Medicines

| DrugName | Revenue | Net_Quantity | Gross_Profit | Transactions | Return_Quantity | Revenue_Share |
| :-- | :-- | :-- | :-- | :-- | :-- | :-- |
| HUMAN ALBUMIN 25% INJ | $311.6K | 168 | $96.6K | 178 | 29 | 10.8% |
| MEROPENEM 1GM INJ | $217.5K | 295 | $143.7K | 166 | 49 | 7.5% |
| LIPOSOMAL AMPHOTERICIN B 50MG INJ | $103.7K | 58 | $8.6K | 29 | 7 | 3.6% |
| PARACETAMOL 1GM IV INJ | $94.1K | 502 | $72.2K | 396 | 91 | 3.3% |
| TIGECYCLINE 50MG INJ | $91.4K | 77 | $62.2K | 55 | 15 | 3.2% |
| MULTIPLE ELECTROLYTES 500ML IVF | $88.0K | 754 | $42.4K | 467 | 165 | 3.1% |
| MICAFUNGIN 50MG INJ | $85.8K | 49 | $13.5K | 47 | 14 | 3.0% |
| PIPERACILLIN 4GM+ TAZOBACTAM 500MG | $75.9K | 471 | $45.2K | 255 | 70 | 2.6% |
| SODIUM CHLORIDE IVF 100ML | $61.4K | 1050 | $26.7K | 604 | 228 | 2.1% |
| SEVOFLURANE 99.97% | $55.4K | 1193 | $49.8K | 28 | 0 | 1.9% |

## Top Categories

| SubCat1 | Revenue | Net_Quantity | Gross_Profit | Transactions | Return_Quantity | Revenue_Share |
| :-- | :-- | :-- | :-- | :-- | :-- | :-- |
| ANTI-INFECTIVES | $1.01M | 2609 | $463.4K | 1641 | 339 | 35.1% |
| INTRAVENOUS & OTHER STERILE SOLUTIONS | $721.3K | 5212 | $250.4K | 3186 | 956 | 25.1% |
| CARDIOVASCULAR & HEMATOPOIETIC SYSTEM | $207.4K | 2028 | $88.2K | 1480 | 447 | 7.2% |
| CENTRAL NERVOUS SYSTEM | $165.7K | 1662 | $99.3K | 1261 | 262 | 5.8% |
| GASTROINTESTINAL & HEPATOBILIARY SYSTEM | $145.3K | 2177 | $47.9K | 1736 | 300 | 5.1% |
| ANAESTHETICS | $122.7K | 2251 | $81.2K | 591 | 54 | 4.3% |
| IMMUNOLOGY | $91.5K | 190 | $15.5K | 186 | 26 | 3.2% |
| RESPIRATORY SYSTEM | $83.0K | 1465 | $51.0K | 593 | 320 | 2.9% |
| ONCOLOGY | $74.1K | 198 | $19.3K | 64 | 0 | 2.6% |
| HORMONES | $67.3K | 480 | $39.7K | 291 | 60 | 2.3% |

## High-risk Medicines To Review First

| DrugName | SubCat1 | ABC_Class | Avg_Daily_Demand | Reorder_Point | Recommended_Order_Qty | Revenue |
| :-- | :-- | :-- | :-- | :-- | :-- | :-- |
| Unknown | Unknown | A | 19.45 | 453.54 | 1,392.57 | $436.0K |
| HUMAN ALBUMIN 25% INJ | INTRAVENOUS & OTHER STERILE SOLUTIONS | A | 0.46 | 13.71 | 22.92 | $311.6K |
| MEROPENEM 1GM INJ | ANTI-INFECTIVES | A | 0.81 | 24.47 | 68.66 | $217.5K |
| LIPOSOMAL AMPHOTERICIN B 50MG INJ | ANTI-INFECTIVES | A | 0.16 | 15.97 | 14.70 | $103.7K |
| PARACETAMOL 1GM IV INJ | CENTRAL NERVOUS SYSTEM | A | 1.38 | 32.61 | 214.49 | $94.1K |
| TIGECYCLINE 50MG INJ | ANTI-INFECTIVES | A | 0.21 | 12.86 | 28.50 | $91.4K |
| MULTIPLE ELECTROLYTES 500ML IVF | INTRAVENOUS & OTHER STERILE SOLUTIONS | A | 2.07 | 48.73 | 223.24 | $88.0K |
| MICAFUNGIN 50MG INJ | ANTI-INFECTIVES | A | 0.13 | 10.32 | 11.53 | $85.8K |
| PIPERACILLIN 4GM+ TAZOBACTAM 500MG | ANTI-INFECTIVES | A | 1.29 | 32.53 | 170.02 | $75.9K |
| HUMAN ALBUMIN LOW SALT 20% 100ML IV FLUID | INTRAVENOUS & OTHER STERILE SOLUTIONS | A | 0.04 | 6.56 | 7.30 | $18.4K |

## Recommendations

1. Review high-risk A-class medicines first because they combine high revenue importance with low stock coverage.
2. Use reorder point and safety stock as operational guardrails instead of waiting for stockout events.
3. Track returns separately from sales because return quantity affects net demand and bounce-rate interpretation.
4. Reforecast demand weekly so the reorder policy reacts to changing hospital demand patterns.
5. Add actual stock-on-hand and supplier lead-time fields in the next iteration to convert this from decision support into a production replenishment system.
