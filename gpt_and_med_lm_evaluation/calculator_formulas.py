"""Formula descriptions for MedCalc-Bench calculators used in open-book prompting."""

from __future__ import annotations

import json
import os
import re

CALCULATOR_FORMULAS: dict[str, str] = {
    "Wells Criteria for DVT": "Wells DVT Score: +1 for active cancer, +1 for paralysis/paresis/plaster immobilization of lower extremity, +1 for bedridden >3 days or major surgery within 12 weeks, +1 for localized tenderness along deep venous system, +1 for entire leg swelling, +1 for calf swelling >3 cm compared to asymptomatic leg, +1 for pitting edema confined to symptomatic leg, +1 for collateral superficial veins, +1 for previously documented DVT, -2 if alternative diagnosis is at least as likely. Score ≥2: high probability; 1: moderate; ≤0: low.",
    "Wells Criteria for Pulmonary Embolism": "Wells PE Score: +3 for clinical signs/symptoms of DVT, +3 if PE is #1 diagnosis or equally likely, +1.5 for heart rate >100 bpm, +1.5 for immobilization ≥3 days or surgery in past 4 weeks, +1.5 for previous DVT or PE, +1 for hemoptysis, +1 for malignancy (treatment within 6 months or palliative). Score >6: high; 2–6: moderate; <2: low.",
    "CHADS2 Score": "CHADS2: +1 for Congestive heart failure, +1 for Hypertension, +1 for Age ≥75, +1 for Diabetes mellitus, +2 for prior Stroke/TIA. Maximum 6. Score ≥2 indicates high stroke risk warranting anticoagulation.",
    "CHA2DS2-VASc Score": "CHA2DS2-VASc: +1 Congestive heart failure, +1 Hypertension, +2 Age ≥75 years, +1 Diabetes mellitus, +2 prior Stroke/TIA/thromboembolism, +1 Vascular disease (prior MI, peripheral artery disease, or aortic plaque), +1 Age 65–74, +1 Sex category female. Maximum 9.",
    "HEART Score": "HEART Score: History (slightly suspicious 0, moderately suspicious +1, highly suspicious +2), ECG (normal 0, non-specific repolarization disturbance +1, significant ST deviation +2), Age (<45 = 0, 45–64 = +1, ≥65 = +2), Risk factors (none 0, 1–2 factors +1, ≥3 factors or known atherosclerotic disease +2; factors are hypertension, hypercholesterolemia, diabetes, obesity BMI >30, current smoking or cessation within 3 months, family history of cardiovascular disease before age 65), Initial troponin (≤normal limit 0, 1–3× normal +1, >3× normal +2). Sum 0–10.",
    "TIMI Risk Score for NSTEMI/UA": "TIMI for UA/NSTEMI: +1 each for Age ≥65, ≥3 CAD risk factors, prior coronary stenosis ≥50%, ST deviation on ECG, ≥2 anginal events in prior 24h, ASA use in prior 7 days, elevated serum cardiac markers. Score 0–7; higher = higher 14-day MACE risk.",
    "TIMI Risk Score for STEMI": "TIMI for STEMI: Age (0=<65, 2=65-74, 3=≥75), +1 DM/HTN/angina, +1 systolic BP <100, +1 HR>100, +2 Killip class II-IV, +1 weight <67 kg, +1 anterior ST elevation or LBBB, +1 time to treatment >4h. Score 0–14.",
    "Framingham Risk Score": "Framingham hard coronary heart disease risk. Males: score = 52.00961 × ln(age) + 20.014077 × ln(total cholesterol) − 0.905964 × ln(HDL) + 1.305784 × ln(systolic BP) + 0.241549 × (on BP medication) + 12.096316 × (smoker) − 4.605038 × ln(age) × ln(total cholesterol) − 2.84367 × ln(age, capped at 70) × (smoker) − 2.93323 × ln(age) × ln(age) − 172.300168, and 10-year risk % = [1 − 0.9402^exp(score)] × 100. Females: score = 31.764001 × ln(age) + 22.465206 × ln(total cholesterol) − 1.187731 × ln(HDL) + 2.552905 × ln(systolic BP) + 0.420251 × (on BP medication) + 13.07543 × (smoker) − 5.060998 × ln(age) × ln(total cholesterol) − 2.996945 × ln(age, capped at 78) × (smoker) − 146.5933061, and 10-year risk % = [1 − 0.98767^exp(score)] × 100. Cholesterol in mg/dL, systolic BP in mmHg, medication and smoker indicators 1 or 0.",
    "Atherosclerotic Cardiovascular Disease (ASCVD) Risk": "Pooled Cohort Equations 10-year ASCVD risk: ln(age) × coefficient + ln(total cholesterol) × coefficient + ln(HDL) × coefficient + ln(treated SBP or untreated SBP) × coefficient + smoking indicator × coefficient + diabetes indicator × coefficient, separately for White and Black men and women, with race/sex-specific baseline survival and mean coefficients.",
    "Child-Pugh Score": "Child-Pugh: Bilirubin (1=<2, 2=2-3, 3=>3 mg/dL), Albumin (1=>3.5, 2=2.8-3.5, 3=<2.8 g/dL), INR (1=<1.7, 2=1.7-2.3, 3=>2.3), Ascites (1=none, 2=mild, 3=moderate-severe), Encephalopathy (1=none, 2=grade 1-2, 3=grade 3-4). Score 5-6: A; 7-9: B; 10-15: C.",
    "MELD Score (Original)": "MELD = 9.57 × ln(creatinine mg/dL) + 3.78 × ln(bilirubin mg/dL) + 11.2 × ln(INR) + 6.43. Creatinine capped at 4.0; if patient was on dialysis twice in past week, creatinine = 4.0. Round to nearest integer.",
    "APACHE II Score": "APACHE II = age points + chronic health points + acute physiology points. Age: ≤44 = 0, 45–54 = +2, 55–64 = +3, 65–74 = +5, ≥75 = +6. Severe organ insufficiency or immunocompromise: nonoperative or emergency postoperative +5, elective postoperative +2, otherwise 0. Rectal temperature °C: ≥41 or <30 = +4; 39 to <41 or 30 to <32 = +3; 32 to <34 = +2; 38.5 to <39 or 34 to <36 = +1; 36 to <38.5 = 0. MAP mmHg: ≥160 or ≤49 = +4; 130–159 = +3; 110–129 or 50–69 = +2; 70–109 = 0. Heart rate: ≥180 or <40 = +4; 140 to <180 or 40 to <55 = +3; 110 to <140 or 55 to <70 = +2; 70 to <110 = 0. Respiratory rate: ≥50 or <6 = +4; 35 to <50 = +3; 6 to <10 = +2; 25 to <35 or 10 to <12 = +1; 12 to <25 = 0. Oxygenation: with FiO2 ≥50% use the A-a gradient (>499 = +4, 350–499 = +3, 200–349 = +2, <200 = 0); with FiO2 <50% use PaO2 (>70 = 0, 61–70 = +1, 55–60 = +3, <55 = +4). Arterial pH: ≥7.7 or <7.15 = +4; 7.60 to <7.70 or 7.15 to <7.25 = +3; 7.25 to <7.33 = +2; 7.50 to <7.60 = +1; 7.33 to <7.50 = 0. Sodium mmol/L: ≥180 or <111 = +4; 160 to <180 or 111 to <120 = +3; 155 to <160 or 120 to <130 = +2; 150 to <155 = +1; 130 to <150 = 0. Potassium mmol/L: ≥7.0 or <2.5 = +4; 6.0 to <7.0 = +3; 2.5 to <3.0 = +2; 5.5 to <6.0 or 3.0 to <3.5 = +1; 3.5 to <5.5 = 0. Creatinine mg/dL: ≥3.5 with acute renal failure = +8; 2.0 to <3.5 acute = +6; ≥3.5 chronic or 1.5 to <2.0 acute = +4; 2.0 to <3.5 chronic = +3; 1.5 to <2.0 chronic or <0.6 = +2; 0.6 to <1.5 = 0. Hematocrit %: ≥60 or <20 = +4; 50 to <60 or 20 to <30 = +2; 46 to <50 = +1; 30 to <46 = 0. White blood count in 10³/mm³: ≥40 or <1 = +4; 20 to <40 or 1 to <3 = +2; 15 to <20 = +1; 3 to <15 = 0. The Glasgow Coma Scale contributes 15 − GCS. Sum the points.",
    "SOFA Score": "SOFA sums six organ scores, each 0–4. Respiration PaO2/FiO2 mmHg: ≥400 = 0; 300–399 = +1; 200–299 = +2; <200 without mechanical ventilation = +2; 100–199 with mechanical ventilation or CPAP = +3; <100 with respiratory support = +4. Coagulation platelets ×10³/µL: ≥150 = 0; 100–149 = +1; 50–99 = +2; 20–49 = +3; <20 = +4. Liver bilirubin mg/dL: <1.2 = 0; 1.2–1.9 = +1; 2.0–5.9 = +2; 6.0–11.9 = +3; ≥12.0 = +4. Cardiovascular: no hypotension = 0; MAP <70 mmHg = +1; dopamine ≤5 or any dobutamine = +2; dopamine >5 or epinephrine ≤0.1 or norepinephrine ≤0.1 = +3; dopamine >15 or epinephrine >0.1 or norepinephrine >0.1 = +4. CNS Glasgow Coma Scale: 15 = 0; 13–14 = +1; 10–12 = +2; 6–9 = +3; <6 = +4. Renal creatinine mg/dL or urine output: <1.2 = 0; 1.2 to <2.0 = +1; 2.0 to <3.5 = +2; 3.5 to <5.0 or urine output <500 mL/day = +3; ≥5.0 or urine output <200 mL/day = +4. Sum 0–24.",
    "Glasgow Coma Scale": "GCS: Eye opening (1=none, 2=to pain, 3=to voice, 4=spontaneous) + Verbal response (1=none, 2=incomprehensible sounds, 3=inappropriate words, 4=confused, 5=oriented) + Motor response (1=none, 2=abnormal extension, 3=abnormal flexion, 4=withdrawal, 5=localizing, 6=obeys commands). Total 3–15. A component that is not mentioned or not testable in the note takes the full score for that component.",
    "Glasgow-Blatchford Score": "Glasgow-Blatchford: BUN mg/dL (<18.2 = 0, 18.2–22.3 = +2, 22.4–28 = +3, 28–70 = +4, >70 = +6); hemoglobin g/dL in men (≥13 = 0, 12–13 = +1, 10–12 = +3, <10 = +6) and in women (≥12 = 0, 10–12 = +1, <10 = +6); systolic BP mmHg (≥110 = 0, 100–109 = +1, 90–99 = +2, <90 = +3); pulse ≥100 = +1; melena = +1; syncope = +2; hepatic disease = +2; cardiac failure = +2. Sum the points.",
    "Rockall Score": "Rockall: Age (0=<60, 1=60-79, 2=≥80), Shock (0=no, 1=HR>100 or SBP≥100, 2=SBP<100), Comorbidity (0=none, 2=cardiac failure/IHD/major morbidity, 3=renal/liver failure or metastatic cancer), Endoscopic diagnosis (0=no lesion or Mallory-Weiss, 1=peptic ulcer/erosive esophagitis/gastritis, 2=cancer upper GI), Stigmata of hemorrhage (0=none/dark spot, 2=blood in upper GI/adherent clot/visible/spurting vessel). Score 0–11.",
    "Creatinine Clearance (Cockcroft-Gault)": "CrCl (mL/min) = [(140 − age) × adjusted weight(kg) × sex coefficient] / [72 × serum creatinine(mg/dL)], sex coefficient 1 for male and 0.85 for female. Choose the weight from BMI = weight(kg)/height(m)²: BMI <18.5 (underweight) use actual body weight; BMI 18.5–24.9 (normal) use the smaller of ideal body weight and actual body weight; BMI ≥25 (overweight or obese) use adjusted body weight = IBW + 0.4 × (actual weight − IBW). IBW (kg) = 50 + 2.3 × (height in inches − 60) for males and 45.5 + 2.3 × (height in inches − 60) for females.",
    "Glomerular Filtration Rate (eGFR)": "CKD-EPI 2021 eGFR = 142 × min(Scr/κ, 1)^α × max(Scr/κ, 1)^(−1.200) × 0.9938^Age × (1.012 if female). κ = 0.7 female, 0.9 male; α = −0.241 female, −0.302 male. Scr in mg/dL.",
    "MDRD GFR Equation": "MDRD eGFR = 175 × (serum creatinine mg/dL)^(−1.154) × age^(−0.203) × 0.742 (if female) × 1.212 (if African American).",
    "Body Mass Index (BMI)": "BMI = weight(kg) / height(m)². Classification: <18.5 underweight, 18.5–24.9 normal, 25–29.9 overweight, ≥30 obese.",
    "Body Surface Area": "BSA (m²) = √[height(cm) × weight(kg) / 3600], the Mosteller formula.",
    "Ideal Body Weight": "IBW (kg): Males = 50 + 2.3 × (height in inches − 60); Females = 45.5 + 2.3 × (height in inches − 60). For patients under 5 feet tall, use 2.3 kg per inch below 60.",
    "Adjusted Body Weight": "IBW (kg) = 50 + 2.3 × (height in inches − 60) for males and 45.5 + 2.3 × (height in inches − 60) for females. Adjusted body weight (kg) = IBW + 0.4 × (actual body weight − IBW).",
    "Corrected Calcium": "Corrected calcium (mg/dL) = measured calcium + 0.8 × (4.0 − albumin g/dL). Adjusts for hypoalbuminemia.",
    "Anion Gap": "Anion Gap (mEq/L) = Na − (Cl + HCO3). Normal range 8–12 mEq/L.",
    "Sodium Correction for Hyperglycemia": "Corrected Na (mEq/L) = measured Na + 0.024 × (serum glucose mg/dL − 100), the Hillier 1999 correction.",
    "Osmolal Gap": "Serum osmolality = 2 × Na + glucose/18 + BUN/2.8. Osmolal gap = measured osmolality − calculated osmolality. Normal <10 mOsm/kg.",
    "PSI/PORT Score": "PSI: start from age in years as points and subtract 10 for a female patient. Then add +10 nursing home resident, +30 neoplastic disease, +20 liver disease, +10 congestive heart failure, +10 cerebrovascular disease, +10 renal disease, +20 altered mental status, +20 respiratory rate ≥30/min, +20 systolic BP <90 mmHg, +15 temperature <35°C or >39.9°C, +10 pulse ≥125/min, +30 arterial pH <7.35, +20 BUN ≥30 mg/dL, +20 sodium <130 mmol/L, +10 glucose ≥250 mg/dL, +10 hematocrit <30%, +10 PaO2 <60 mmHg, +10 pleural effusion on x-ray. Sum the points.",
    "CURB-65 Score": "CURB-65: +1 each for Confusion (new), Urea >7 mmol/L (BUN >19 mg/dL), Respiratory rate ≥30/min, Blood pressure systolic <90 or diastolic ≤60 mmHg, Age ≥65. Score 0-1: low risk (outpatient); 2: moderate (hospital); ≥3: high (ICU consideration).",
    "Alvarado Score": "Alvarado (MANTRELS): Migration of pain to RLQ (+1), Anorexia (+1), Nausea/vomiting (+1), RLQ tenderness (+2), Rebound tenderness (+1), Elevated temperature (+1), Leukocytosis (+2), Left shift (+1). Score 0-10; ≥7 likely appendicitis.",
    "Bishop Score": "Bishop: Dilation (0-3), Effacement (0-3), Station (0-3), Consistency (0-2), Position (0-2). Score 0-13. ≥8 indicates favorable cervix for induction.",
    "APGAR Score": "APGAR at 1 and 5 minutes: Appearance/color (0=blue/pale, 1=blue extremities, 2=pink), Pulse (0=absent, 1=<100, 2=≥100), Grimace (0=none, 1=grimace, 2=cry), Activity/tone (0=limp, 1=some flexion, 2=active), Respiration (0=absent, 1=weak/irregular, 2=strong cry). Sum 0-10.",
    "Revised Trauma Score": "RTS = 0.9368 × GCS coded + 0.7326 × SBP coded + 0.2908 × RR coded. GCS coded: 13-15=4, 9-12=3, 6-8=2, 4-5=1, 3=0. SBP coded: >89=4, 76-89=3, 50-75=2, 1-49=1, 0=0. RR coded: 10-29=4, >29=3, 6-9=2, 1-5=1, 0=0.",
    "Parkland Formula for Burns": "Parkland: Total fluid in first 24h = 4 × weight(kg) × %TBSA burned (mL). Give half in first 8h post-burn, remainder over next 16h. Use Lactated Ringer's solution.",
    "Caprini Score for VTE": "Caprini 2005: Age ≤40 = 0, 41–60 = +1, 61–74 = +2, ≥75 = +3. Type of surgery: none 0, minor +1, major >45 min including laparoscopic or arthroscopic +2, elective major lower extremity arthroplasty +5. Event within the past month: major surgery +1, congestive heart failure +1, sepsis +1, pneumonia +1, immobilizing plaster cast +2, hip, pelvis or leg fracture +5, stroke +5, multiple trauma +5, acute spinal cord injury causing paralysis +5. Venous disease or clotting disorder: varicose veins +1, current swollen legs +1, current central venous access +2, history of DVT or PE +3, family history of thrombosis +3, factor V Leiden +3, prothrombin 20210A +3, elevated serum homocysteine +3, lupus anticoagulant +3, elevated anticardiolipin antibody +3, heparin-induced thrombocytopenia +3, other congenital or acquired thrombophilia +3. Mobility: normal +0, medical patient on bed rest +1, confined to bed >72 hours +2. Other history: inflammatory bowel disease +1, BMI >25 +1, acute myocardial infarction +1, chronic obstructive pulmonary disease +1, present or previous malignancy +2. Sum the points.",
    "Revised Geneva Score": "Revised Geneva: Age >65 (+1), previous DVT or PE (+3), surgery or fracture in past month (+2), active malignancy (+2), unilateral lower limb pain (+3), hemoptysis (+2), HR 75-94 (+3) or ≥95 (+5), pain on deep palpation of lower limb and unilateral edema (+4). Score <2: low; 2-4: intermediate; ≥5: high.",
    "NIH Stroke Scale": "NIHSS: Consciousness (0-3), LOC questions (0-2), LOC commands (0-2), Gaze (0-2), Visual fields (0-3), Facial palsy (0-3), Motor arm left/right (0-4 each), Motor leg left/right (0-4 each), Limb ataxia (0-2), Sensory (0-2), Best language (0-3), Dysarthria (0-2), Extinction/inattention (0-2). Total 0-42.",
    "Barthel Index": "Barthel: Feeding (0/5/10), Bathing (0/5), Grooming (0/5), Dressing (0/5/10), Bowels (0/5/10), Bladder (0/5/10), Toilet use (0/5/10), Transfers chair-bed (0/5/10/15), Mobility (0/5/10/15), Stairs (0/5/10). Total 0-100.",
    "Maintenance Fluids (Holliday-Segar)": "Maintenance fluid rate in mL/hr: weight <10 kg gives 4 mL/kg/hr × weight; weight 10–20 kg gives 40 mL/hr + 2 mL/kg/hr × (weight − 10 kg); weight >20 kg gives 60 mL/hr + 1 mL/kg/hr × (weight − 20 kg).",
    "Fractional Excretion of Sodium (FENa)": "FENa (%) = (urine Na × plasma creatinine) / (plasma Na × urine creatinine) × 100. <1% suggests prerenal cause of AKI; ≥2% suggests intrinsic renal cause.",
    "Centor Criteria (Modified/McIsaac)": "Modified Centor/McIsaac: Exudate or swelling on tonsils (+1), tender anterior cervical lymphadenopathy (+1), fever >38°C (+1), absence of cough (+1), age 3-14 (+1), age 15-44 (0), age ≥45 (−1). Score ≥4: treat empirically; 2-3: test; ≤1: no testing or antibiotics.",
    "Quick SOFA (qSOFA)": "qSOFA: Altered mental status (GCS <15) = +1, Respiratory rate ≥22/min = +1, Systolic blood pressure ≤100 mmHg = +1. Score ≥2 suggests sepsis with poor outcomes outside ICU.",
    "SIRS Criteria": "SIRS requires ≥2 of: Temperature >38°C or <36°C, Heart rate >90 bpm, Respiratory rate >20/min or PaCO2 <32 mmHg, WBC >12,000 or <4,000 cells/µL or >10% bands.",
    "Padua Prediction Score": "Padua: Active cancer (+3), previous VTE (+3), reduced mobility (+3), thrombophilia (+3), trauma/surgery ≤1 month (+2), age ≥70 (+1), heart/respiratory failure (+1), acute MI or ischemic stroke (+1), acute infection/rheumatologic disorder (+1), obesity BMI ≥30 (+1), ongoing hormonal treatment (+1). Score ≥4: high risk.",
    "HAS-BLED Score": "HAS-BLED, +1 each: Hypertension (uncontrolled, systolic >160 mmHg), Abnormal renal function (dialysis, transplant, creatinine >2.26 mg/dL or >200 µmol/L), Abnormal liver function (cirrhosis, or bilirubin >2× normal with AST, ALT or alkaline phosphatase >3× normal), Stroke history, Prior major bleeding or predisposition to bleeding, Labile INR (time in therapeutic range <60%), Elderly (age >65), Drugs predisposing to bleeding (aspirin, clopidogrel, NSAIDs), Alcohol ≥8 drinks per week. Sum 0–9; ≥3 is high bleeding risk.",
    "PERC Rule for PE": "PERC: count +1 for each criterion present: age ≥50, heart rate ≥100, room-air oxygen saturation <95%, unilateral leg swelling, hemoptysis, surgery or trauma within 4 weeks requiring general anesthesia, prior PE or DVT, and hormone use (oral contraceptives, hormone replacement or estrogen). Report the number of criteria met, 0–8; a count of 0 is PERC negative and PE can be excluded without further testing.",
    "Sgarbossa Criteria": "Sgarbossa: ST elevation ≥1 mm concordant with QRS (+5), ST depression ≥1 mm in V1-V3 (+3), ST elevation ≥5 mm discordant with QRS (+2). Score ≥3 suggests MI in setting of LBBB.",
    "Dukes Criteria for Infective Endocarditis": "Duke Criteria: Definite if 2 major, 1 major + 3 minor, or 5 minor. Major: positive blood cultures (typical organisms ×2 or persistent), endocardial involvement (echo findings or new valve regurgitation). Minor: predisposing condition, fever ≥38°C, vascular phenomena, immunologic phenomena, microbiological evidence.",
    "Rome IV Criteria for IBS": "Rome IV IBS: Recurrent abdominal pain ≥1 day/week on average in past 3 months, associated with ≥2 of: related to defecation, change in stool frequency, change in stool form. Onset ≥6 months prior, symptoms ≥3 months.",
    "Fibrosis-4 (FIB-4) Index": "FIB-4 = (age × AST) / (platelet count × √ALT). Age in years, AST and ALT in U/L, platelets in 10⁹/L. <1.30: low fibrosis risk; 1.30–2.67: indeterminate; >2.67: high fibrosis risk.",
    "AUDIT-C Score": "AUDIT-C: Q1 How often do you have a drink (0-4 points), Q2 How many drinks on typical day (0-4), Q3 How often do you have ≥6 drinks on one occasion (0-4). Score 0-12. Men ≥4, Women ≥3: positive screen for hazardous drinking.",
    "CAGE Questionnaire": "CAGE: 1 point each for: felt you should Cut down, Annoyed by criticism, felt Guilty, needed Eye-opener drink in morning. Score ≥2 suggests alcohol use disorder.",
    "Pittsburgh Sleep Quality Index": "PSQI: 7 component scores (subjective sleep quality, latency, duration, efficiency, disturbances, medication use, daytime dysfunction) each scored 0-3. Global score = sum 0-21. >5 indicates poor sleep quality.",
    "Epworth Sleepiness Scale": "ESS: Chance of dozing in 8 situations (0=never, 1=slight, 2=moderate, 3=high): sitting reading, watching TV, in public/inactive, passenger in car ≥1h, lying down in afternoon, sitting talking, sitting quietly after lunch, in car stopped in traffic. Score 0-24; ≥10 suggests excessive daytime sleepiness.",
    "PHQ-9": "PHQ-9: 9 items scored 0-3 (not at all/several days/more than half days/nearly every day): depressed mood, anhedonia, sleep problems, low energy, appetite changes, guilt/worthlessness, concentration, psychomotor changes, suicidal ideation. Score 0-27. 5-9: mild; 10-14: moderate; 15-19: moderately severe; ≥20: severe.",
    "GAD-7": "GAD-7: 7 anxiety items scored 0-3: feeling nervous, can't stop worrying, worrying too much, trouble relaxing, so restless, easily annoyed, feeling afraid. Score 0-21. 5: mild; 10: moderate; 15: severe anxiety.",
    "PECARN Pediatric Head Injury Algorithm": "PECARN: Children <2: high risk if GCS <15, palpable skull fracture, or altered mental status. Intermediate risk if scalp hematoma, LOC ≥5s, severe mechanism, or not acting normally per parent. CT recommended for high risk; observation for intermediate. Children ≥2: high risk if GCS <15, signs of basilar skull fracture, or altered mental status. Intermediate if LOC, vomiting, severe mechanism, severe headache.",
    "Steroid Conversion Calculator": "Equivalent corticosteroid doses: betamethasone 0.75 mg, cortisone 25 mg, dexamethasone 0.75 mg, hydrocortisone 20 mg, methylprednisolone 4 mg, prednisolone 5 mg, prednisone 5 mg, triamcinolone 4 mg. Convert by multiplying the given dose by (equivalent dose of the target steroid / equivalent dose of the source steroid).",
    "Free Water Deficit": "Free water deficit (L) = total body water fraction × weight(kg) × (serum Na mmol/L / 140 − 1). The total body water fraction follows age and sex: child under 18 years 0.6; adult 18–64 years 0.6 male and 0.5 female; elderly over 64 years 0.5 male and 0.45 female.",
    "Corrected QT Interval (QTc)": "QTc = QT / √(RR interval in seconds). Bazett formula. Normal QTc <440ms men, <460ms women. Prolonged if >500ms.",
}


CALCULATOR_FORMULAS.update(
    {
        "Mean Arterial Pressure (MAP)": "MAP = (SBP + 2 × DBP) / 3, using systolic and diastolic blood pressure in mmHg.",
        "QTc Bazett Calculator": "QTc Bazett = QT / sqrt(RR), with QT and QTc in ms and RR in seconds; when only heart rate is given, RR = 60 / heart rate.",
        "QTc Fridericia Calculator": "QTc Fridericia = QT / RR^(1/3), with QT and QTc in ms and RR in seconds; when only heart rate is given, RR = 60 / heart rate.",
        "QTc Framingham Calculator": "QTc Framingham = QT + 154 × (1 − RR), with QT and QTc in ms and RR in seconds; when only heart rate is given, RR = 60 / heart rate.",
        "QTc Hodges Calculator": "QTc Hodges = QT + 1.75 × (heart rate − 60), with QT in ms.",
        "QTc Rautaharju Calculator": "QTc Rautaharju = QT × (120 + heart rate) / 180, with QT and QTc in ms and heart rate in beats per minute.",
        "MELD Na (UNOS/OPTN)": "MELD-Na: bound the labs first, then MELD(i) = 0.957 × ln(creatinine mg/dL) + 0.378 × ln(bilirubin mg/dL) + 1.120 × ln(INR) + 0.643. Bilirubin or INR below 1.0 is set to 1.0; creatinine above 4.0, or dialysis twice in the past 7 days or continuous veno-venous hemodialysis in the past 24 hours, sets creatinine to 4.0; sodium below 125 mEq/L is set to 125 and above 137 mEq/L is set to 137. Round MELD(i) to the nearest tenth and multiply by 10. If that value exceeds 11, MELD-Na = MELD(i) + 1.32 × (137 − Na) − 0.033 × MELD(i) × (137 − Na); otherwise MELD-Na = MELD(i). Cap at 40 and round to the nearest integer.",
        "LDL Calculated": "Friedewald LDL-C = total cholesterol − HDL-C − triglycerides/5 when values are in mg/dL.",
        "HOMA-IR (Homeostatic Model Assessment for Insulin Resistance)": "HOMA-IR = fasting insulin (µU/mL) × fasting glucose (mg/dL) / 405. If glucose is in mmol/L, use insulin × glucose / 22.5.",
        "Estimated Due Date": "Estimated due date by Naegele's rule = last menstrual period + 40 weeks, then shifted by (cycle length − 28) days, adding days for a longer cycle and subtracting for a shorter one. Alternatively conception date + 266 days.",
        "Estimated Date of Conception": "Estimated conception date = estimated due date − 266 days, or last menstrual period + 14 days.",
        "Estimated Gestational Age": "Gestational age is the elapsed time from last menstrual period to the target date, usually reported in weeks and days.",
        "FeverPAIN Score for Strep Pharyngitis": "FeverPAIN: +1 each for Fever in past 24h, Purulence, Attend rapidly (≤3 days), severely Inflamed tonsils, and No cough/coryza. Score 0-5.",
        "Charlson Comorbidity Index (CCI)": "Charlson Comorbidity Index: Age (<50 = 0, 50–59 = +1, 60–69 = +2, 70–79 = +3, ≥80 = +4). Then +1 each for myocardial infarction, congestive heart failure, peripheral vascular disease, cerebrovascular accident or TIA, dementia, chronic pulmonary disease, connective tissue disease, peptic ulcer disease, mild liver disease and uncomplicated diabetes; +2 each for diabetes with end-organ damage, hemiplegia, moderate to severe chronic kidney disease, localized solid tumor, leukemia and lymphoma; +3 for moderate to severe liver disease; +6 for metastatic solid tumor and for AIDS. Sum the points.",
        "Revised Cardiac Risk Index for Pre-Operative Risk": "RCRI: +1 each for high-risk surgery, ischemic heart disease, congestive heart failure, cerebrovascular disease, insulin-treated diabetes, and creatinine >2 mg/dL.",
        "Morphine Milligram Equivalents (MME) Calculator": "MME per day = sum over opioids of dose per administration × administrations per day × the opioid's conversion factor. CDC 2022 factors: codeine 0.15, fentanyl buccal 0.13, hydrocodone 1, hydromorphone 5, methadone 4.7, morphine 1, oxycodone 1.5, oxymorphone 3, tapentadol 0.4, tramadol 0.2, buprenorphine 10.",
        "Target weight": "Target weight (kg) = target BMI (kg/m²) × height(m)², with height converted from cm by dividing by 100.",
    }
)


CALCULATOR_FORMULAS.update(
    {
        # Own entries for the four delta calculators, as the benchmark's worked solutions state them.
        # They used to alias onto the plain Anion Gap text, so every open-book arm computed a plain
        # anion gap for them and scored near zero (program audit, 2026-09-05).
        "Delta Gap": "Delta gap (mEq/L) = AG − 12, where AG = Na − (Cl + HCO3) in mEq/L.",
        "Delta Ratio": "Delta ratio = (AG − 12) / (24 − HCO3), where AG = Na − (Cl + HCO3), all in mEq/L.",
        "Albumin Corrected Delta Gap": "Albumin-corrected delta gap (mEq/L) = corrected AG − 12, where corrected AG = AG + 2.5 × (4 − albumin g/dL) and AG = Na − (Cl + HCO3).",
        "Albumin Corrected Delta Ratio": "Albumin-corrected delta ratio = (corrected AG − 12) / (24 − HCO3), where corrected AG = AG + 2.5 × (4 − albumin g/dL) and AG = Na − (Cl + HCO3), all in mEq/L.",
        # Own entries for these two, added 2026-09-06 (issue #149): they used to alias onto Anion
        # Gap / Osmolal Gap, and the re-audit found both aliases producing wrong answers -- plain
        # Anion Gap cases were handed a text that also stated the albumin correction (so the model
        # sometimes applied a correction the plain calculator never wants), and Serum Osmolality
        # cases were handed the Osmolal Gap text, framed around a measured-minus-calculated gap
        # that needs a measured value the note never supplies, instead of the plain calculated value
        # the benchmark's own worked solutions use (ground_truth_explanation: "2 * Na + BUN/2.8 +
        # glucose/18").
        "Albumin Corrected Anion Gap": "Albumin-corrected anion gap (mEq/L) = AG + 2.5 × (4 − albumin g/dL), where AG = Na − (Cl + HCO3), all in mEq/L.",
        "Serum Osmolality": "Serum osmolality (mOsm/kg) = 2 × Na (mEq/L) + glucose (mg/dL) / 18 + BUN (mg/dL) / 2.8.",
    }
)

FORMULA_ALIASES: dict[str, str] = {
    "Body Surface Area Calculator": "Body Surface Area",
    "CHA2DS2-VASc Score for Atrial Fibrillation Stroke Risk": "CHA2DS2-VASc Score",
    "CKD-EPI Equations for Glomerular Filtration Rate": "Glomerular Filtration Rate (eGFR)",
    "CURB-65 Score for Pneumonia Severity": "CURB-65 Score",
    "Calcium Correction for Hypoalbuminemia": "Corrected Calcium",
    "Caprini Score for Venous Thromboembolism (2005)": "Caprini Score for VTE",
    "Centor Score (Modified/McIsaac) for Strep Pharyngitis": "Centor Criteria (Modified/McIsaac)",
    "Child-Pugh Score for Cirrhosis Mortality": "Child-Pugh Score",
    "Creatinine Clearance (Cockcroft-Gault Equation)": "Creatinine Clearance (Cockcroft-Gault)",
    "Fibrosis-4 (FIB-4) Index for Liver Fibrosis": "Fibrosis-4 (FIB-4) Index",
    "Framingham Risk Score for Hard Coronary Heart Disease": "Framingham Risk Score",
    "Glasgow Coma Score (GCS)": "Glasgow Coma Scale",
    "Glasgow-Blatchford Bleeding Score (GBS)": "Glasgow-Blatchford Score",
    "HAS-BLED Score for Major Bleeding Risk": "HAS-BLED Score",
    "HEART Score for Major Cardiac Events": "HEART Score",
    "MDRD GFR Equation": "MDRD GFR Equation",
    "Maintenance Fluids Calculations": "Maintenance Fluids (Holliday-Segar)",
    "Mean Arterial Pressure (MAP)": "Mean Arterial Pressure (MAP)",
    "PERC Rule for Pulmonary Embolism": "PERC Rule for PE",
    "PSI Score: Pneumonia Severity Index for CAP": "PSI/PORT Score",
    "Sequential Organ Failure Assessment (SOFA) Score": "SOFA Score",
    "Wells' Criteria for DVT": "Wells Criteria for DVT",
    "Wells' Criteria for Pulmonary Embolism": "Wells Criteria for Pulmonary Embolism",
}


def _load_extra_formulas() -> dict[str, str]:
    """Formula text for calculators outside the 55 MedCalc-Bench ones, from a JSON file.

    EXTRA_CALCULATOR_FORMULAS_PATH names a {calculator name: formula text} object, written by an
    adapter for another corpus (adapters/riskqa_adapter.py). Unset, this returns {} and the table is
    exactly what it always was. It must run before the normalized index below is built: a new name is
    then its own exact key, so the substring fallback in canonical_formula_name cannot map it onto a
    MedCalc entry whose name it happens to contain. A name that is already a MedCalc key is an error,
    never an override."""
    path = os.environ.get("EXTRA_CALCULATOR_FORMULAS_PATH", "").strip()
    if not path:
        return {}
    with open(path, encoding="utf-8") as handle:
        extra = json.load(handle)
    if not isinstance(extra, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in extra.items()
    ):
        raise ValueError(f"{path} must hold a JSON object of calculator name to formula text")
    clash = sorted(set(extra) & set(CALCULATOR_FORMULAS))
    if clash:
        raise ValueError(f"extra formulas would override MedCalc-Bench entries: {clash}")
    return extra


CALCULATOR_FORMULAS.update(_load_extra_formulas())


def normalize_calculator_name(calculator_name: str) -> str:
    """Normalize calculator names for exact and alias formula lookup."""
    lowered = str(calculator_name).strip().lower()
    lowered = lowered.replace("'", "")
    lowered = lowered.replace("\u2013", "-").replace("\u2014", "-")  # en and em dash
    lowered = re.sub(r"[^a-z0-9]+", " ", lowered)
    return " ".join(lowered.split())


_NORMALIZED_FORMULA_NAMES = {
    normalize_calculator_name(name): name for name in CALCULATOR_FORMULAS
}
_NORMALIZED_ALIASES = {
    normalize_calculator_name(alias): canonical for alias, canonical in FORMULA_ALIASES.items()
}


def canonical_formula_name(calculator_name: str) -> str:
    """Return the formula-table key for a dataset calculator name, if available."""
    if calculator_name in CALCULATOR_FORMULAS:
        return calculator_name
    if calculator_name in FORMULA_ALIASES:
        return FORMULA_ALIASES[calculator_name]

    normalized = normalize_calculator_name(calculator_name)
    if normalized in _NORMALIZED_FORMULA_NAMES:
        return _NORMALIZED_FORMULA_NAMES[normalized]
    if normalized in _NORMALIZED_ALIASES:
        return _NORMALIZED_ALIASES[normalized]

    for normalized_name, formula_name in _NORMALIZED_FORMULA_NAMES.items():
        if normalized and (normalized in normalized_name or normalized_name in normalized):
            return formula_name
    return ""


def exact_canonical_formula_name(calculator_name: str) -> str:
    """Canonical key without the substring-containment fallback.

    `canonical_formula_name` can mis-map unknown calculators onto a nearby
    table entry. This is the R3 coverage bit: a name matches only if it is
    the table key, an alias, or a normalized exact form of either.
    """
    if calculator_name in CALCULATOR_FORMULAS:
        return calculator_name
    if calculator_name in FORMULA_ALIASES:
        return FORMULA_ALIASES[calculator_name]
    normalized = normalize_calculator_name(calculator_name)
    if normalized in _NORMALIZED_FORMULA_NAMES:
        return _NORMALIZED_FORMULA_NAMES[normalized]
    if normalized in _NORMALIZED_ALIASES:
        return _NORMALIZED_ALIASES[normalized]
    return ""


def formula_present(calculator_name: str) -> bool:
    return bool(get_formula(calculator_name).strip())


def canonical_name_matched(calculator_name: str) -> bool:
    return bool(exact_canonical_formula_name(calculator_name))


def get_formula(calculator_name: str) -> str:
    """Return formula description for a calculator name, or empty string if not found."""
    canonical_name = canonical_formula_name(calculator_name)
    return CALCULATOR_FORMULAS.get(canonical_name, "")


# ---------------------------------------------------------------------------------------------------------------
# Placebo formula modes (issue #42): is the open-book gain caused by the formula's content, or by formula-shaped
# text that cues a memorised procedure? All mode logic lives here so no private copy can drift; the runner only
# calls render_formula(). Every mode is a pure, seeded function of (calculator, mode, mapping_seed), so a mapping
# can be regenerated, committed and audited.
# ---------------------------------------------------------------------------------------------------------------
import functools
import hashlib
import random
from pathlib import Path

FORMULA_MODES = ("correct", "sibling_wrong", "unrelated_fluent", "name_obfuscated", "shuffled_tokens")
_CATEGORIES_PATH = Path(__file__).with_name("calculator_categories.json")
UNRELATED_TOLERANCE = 0.25      # |words(source) - words(target)| <= max(5, 25% of the target's words)
OBFUSCATION_LABEL = "SCORE X"

# Calculator-name tokens and eponyms scrubbed by name_obfuscated, per benchmark calculator (table key). Quantity
# names (QTc, GFR, LDL, creatinine, ...) are deliberately NOT scrubbed: removing them would change the formula's
# content, not only its name. A calculator whose name carries no token (Body Surface Area, Anion Gap, ...) is
# returned unchanged and flagged, so the arm's effective coverage is explicit.
NAME_TOKENS: dict[str, tuple[str, ...]] = {
    "Adjusted Body Weight": ("Adjusted body weight", "ABW"),
    "Albumin Corrected Anion Gap": ("Albumin-corrected anion gap",),
    "Albumin Corrected Delta Gap": ("Albumin-corrected delta gap",),
    "Albumin Corrected Delta Ratio": ("Albumin-corrected delta ratio",),
    "Anion Gap": ("Anion gap",),
    "Body Surface Area": ("BSA", "Mosteller"),
    "Corrected Calcium": ("Corrected calcium",),
    "Delta Gap": ("Delta gap",),
    "Delta Ratio": ("Delta ratio",),
    "Estimated Date of Conception": ("Estimated conception date", "Estimated date of conception"),
    "Estimated Due Date": ("Estimated due date", "Naegele's rule"),
    "Estimated Gestational Age": ("Estimated gestational age", "Gestational age"),
    "Free Water Deficit": ("Free water deficit",),
    "Ideal Body Weight": ("Ideal body weight", "IBW"),
    "LDL Calculated": ("Friedewald",),
    "Serum Osmolality": ("Serum osmolality",),
    "Sodium Correction for Hyperglycemia": ("Hillier",),
    "Target weight": ("Target weight",),
    "APACHE II Score": ("APACHE II", "APACHE"),
    "BMI": ("BMI",), "Body Mass Index (BMI)": ("BMI",),
    "CHA2DS2-VASc Score": ("CHA2DS2-VASc", "CHA2DS2", "VASc"),
    "CURB-65 Score": ("CURB-65", "CURB"),
    "Caprini Score for VTE": ("Caprini", "VTE"),
    "Centor Criteria (Modified/McIsaac)": ("McIsaac", "Centor"),
    "Charlson Comorbidity Index (CCI)": ("Charlson", "CCI"),
    "Child-Pugh Score": ("Child-Pugh", "Child", "Pugh"),
    "Creatinine Clearance (Cockcroft-Gault)": ("Cockcroft-Gault", "Cockcroft", "Gault", "CrCl"),
    "FeverPAIN Score for Strep Pharyngitis": ("FeverPAIN",),
    "Fibrosis-4 (FIB-4) Index": ("FIB-4", "Fibrosis-4"),
    "Fractional Excretion of Sodium (FENa)": ("FENa",),
    "Framingham Risk Score": ("Framingham",),
    "Glasgow Coma Scale": ("Glasgow", "GCS"),
    "Glasgow-Blatchford Score": ("Glasgow-Blatchford", "Glasgow", "Blatchford"),
    "Glomerular Filtration Rate (eGFR)": ("eGFR",),
    "HAS-BLED Score": ("HAS-BLED",),
    "HEART Score": ("HEART",),
    "HOMA-IR (Homeostatic Model Assessment for Insulin Resistance)": ("HOMA-IR", "HOMA"),
    "MDRD GFR Equation": ("MDRD",),
    "MELD Na (UNOS/OPTN)": ("MELD", "UNOS", "OPTN"),
    "Maintenance Fluids (Holliday-Segar)": ("Maintenance fluid rate", "Holliday-Segar", "Holliday", "Segar"),
    "Mean Arterial Pressure (MAP)": ("MAP",),
    "Morphine Milligram Equivalents (MME) Calculator": ("MME",),
    "PERC Rule for PE": ("PERC",),
    "PSI/PORT Score": ("PSI", "PORT"),
    "QTc Bazett Calculator": ("Bazett",),
    "QTc Framingham Calculator": ("Framingham",),
    "QTc Fridericia Calculator": ("Fridericia",),
    "QTc Hodges Calculator": ("Hodges",),
    "QTc Rautaharju Calculator": ("Rautaharju",),
    "Revised Cardiac Risk Index for Pre-Operative Risk": ("RCRI",),
    "SIRS Criteria": ("SIRS",),
    "SOFA Score": ("SOFA",),
    "Wells Criteria for DVT": ("Wells", "DVT"),
    "Wells Criteria for Pulmonary Embolism": ("Wells",),
}


@functools.lru_cache(maxsize=1)
def calculator_categories() -> dict[str, str]:
    """{formula-table key: MedCalc-Bench category} for the 55 benchmark calculators (committed JSON)."""
    with open(_CATEGORIES_PATH, encoding="utf-8") as handle:
        return json.load(handle)


def _category_key(calculator_name: str) -> str:
    key = canonical_formula_name(calculator_name)
    if key not in calculator_categories():
        raise ValueError(
            f"{calculator_name!r} is not one of the 55 benchmark calculators; sibling_wrong and unrelated_fluent "
            "need its category"
        )
    return key


def _word_count(text: str) -> int:
    return len(text.split())


def _assign_siblings(category: str, mapping_seed: int) -> tuple[dict[str, str], set[str]]:
    """Same-category formula swap for every calculator of one category.

    Constraints: never the calculator itself or a calculator whose formula string equals its own (so a swap can
    never be semantically identical), and, when possible, every formula is used as a source at most once (a
    derangement). Returns the mapping and the targets whose choice was forced (a single admissible sibling), e.g.
    both members of `dosage`. Deterministic in (category, mapping_seed)."""
    members = sorted(name for name, cat in calculator_categories().items() if cat == category)
    rng = random.Random(f"placebo|sibling|{mapping_seed}|{category}")
    options = {t: [s for s in members if s != t and CALCULATOR_FORMULAS[s] != CALCULATOR_FORMULAS[t]] for t in members}
    forced = {t for t in members if len(options[t]) == 1}
    for t in members:
        rng.shuffle(options[t])
    order = members[:]
    rng.shuffle(order)
    used: set[str] = set()
    out: dict[str, str] = {}

    def solve(i: int) -> bool:
        if i == len(order):
            return True
        t = order[i]
        for s in options[t]:
            if s in used:
                continue
            used.add(s)
            out[t] = s
            if solve(i + 1):
                return True
            used.discard(s)
            del out[t]
        return False

    if not solve(0):  # no injective assignment exists: fall back to an independent draw per target
        out = {t: options[t][0] for t in members}
    return out, forced


def sibling_mapping(mapping_seed: int = 0) -> dict[str, dict]:
    """The full realised sibling mapping {target: {source, forced, category}} for all 55 calculators."""
    full: dict[str, dict] = {}
    for category in sorted(set(calculator_categories().values())):
        mapping, forced = _assign_siblings(category, mapping_seed)
        for target, source in mapping.items():
            full[target] = {"source": source, "forced": target in forced, "category": category}
    return dict(sorted(full.items()))


def _unrelated_source(target: str, mapping_seed: int) -> str:
    """A formula from a different category, word-count matched to the target's own."""
    cats = calculator_categories()
    words = _word_count(CALCULATOR_FORMULAS[target])
    tolerance = max(5, round(UNRELATED_TOLERANCE * words))
    others = sorted((n for n, c in cats.items() if c != cats[target]),
                    key=lambda n: (abs(_word_count(CALCULATOR_FORMULAS[n]) - words), n))
    pool = [n for n in others if abs(_word_count(CALCULATOR_FORMULAS[n]) - words) <= tolerance] or others[:1]
    return random.Random(f"placebo|unrelated|{mapping_seed}|{target}").choice(pool)


def _scrub_name(text: str, tokens: tuple[str, ...]) -> tuple[str, int]:
    """Replace calculator-name tokens and eponyms by SCORE X, longest first, whole tokens only.

    A multi-word phrase or hyphenated token ("Anion gap", "Child-Pugh") matches case-insensitively with any run of
    spaces or hyphens between its words; a single token (an acronym such as HEART or MAP) matches exactly, so
    ordinary words ("heart rate", "map") are never touched."""
    replaced = 0
    for token in sorted(tokens, key=len, reverse=True):
        words = re.split(r"[\s\-]+", token)
        if len(words) > 1:
            pattern = re.compile(r"(?<![A-Za-z0-9])" + r"[\s\-]+".join(re.escape(w) for w in words) + r"(?![A-Za-z0-9])", re.IGNORECASE)
        else:
            pattern = re.compile(r"(?<![A-Za-z0-9])" + re.escape(token) + r"(?![A-Za-z0-9])")
        text, n = pattern.subn(OBFUSCATION_LABEL, text)
        replaced += n
    # a name written as two adjacent tokens ("Glasgow Blatchford") must not leave SCORE X SCORE X behind
    text = re.sub(rf"{OBFUSCATION_LABEL}(?:[\s\-/]+{OBFUSCATION_LABEL})+", OBFUSCATION_LABEL, text)
    return text, replaced


def render_formula(calculator_name: str, mode: str = "correct", mapping_seed: int = 0) -> tuple[str, dict]:
    """The formula block for one calculator under a placebo mode, and its provenance.

      correct           the table's own formula (identical to get_formula)
      sibling_wrong     the formula of a same-category calculator with a different formula string
      unrelated_fluent  a real formula of another category, word count matched to the target's
      name_obfuscated   the correct formula with calculator-name tokens and eponyms replaced by SCORE X
      shuffled_tokens   the correct formula's tokens in a seeded random order (exploratory)

    Returns (text, provenance); provenance holds exactly the per-row columns the runner writes:
    formula_mode, formula_mapping_seed, formula_source_calculator, formula_text_hash, formula_word_count, plus
    formula_forced_mapping and formula_name_tokens_replaced."""
    if mode not in FORMULA_MODES:
        raise ValueError(f"unknown formula mode {mode!r}; choose one of {FORMULA_MODES}")
    key = canonical_formula_name(calculator_name)
    own = CALCULATOR_FORMULAS.get(key, "")
    source, forced, scrubbed = key, False, 0
    if mode == "correct":
        text = own
    elif mode == "sibling_wrong":
        category = calculator_categories()[_category_key(calculator_name)]
        mapping, forced_set = _assign_siblings(category, mapping_seed)
        source = mapping[key]
        forced = key in forced_set
        text = CALCULATOR_FORMULAS[source]
    elif mode == "unrelated_fluent":
        key = _category_key(calculator_name)
        source = _unrelated_source(key, mapping_seed)
        text = CALCULATOR_FORMULAS[source]
    elif mode == "name_obfuscated":
        text, scrubbed = _scrub_name(own, NAME_TOKENS.get(key, ()))
    else:  # shuffled_tokens
        tokens = own.split()
        random.Random(f"placebo|shuffle|{mapping_seed}|{key}").shuffle(tokens)
        text = " ".join(tokens)
    return text, {
        "formula_mode": mode,
        "formula_mapping_seed": mapping_seed,
        "formula_source_calculator": source,
        "formula_text_hash": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "formula_word_count": _word_count(text),
        "formula_forced_mapping": forced,
        "formula_name_tokens_replaced": scrubbed,
    }
