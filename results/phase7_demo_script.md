# DawaSafe demo video script (about 4 minutes)

For the team to record (screen capture of the local app, `streamlit run app/streamlit_app.py`). Use only the
synthetic prescriptions in `data/prescriptions/synthetic/` or typed names; never show a real prescription.
Say clearly at the start and end that DawaSafe is decision support and research, not medical advice.

| Time | Screen | Narration (suggested) |
|---|---|---|
| 0:00-0:20 | Title slide, then the app home with the red disclaimer bar | "India has over 2.5 lakh medicine brands, and many look or sound alike but contain different drugs, for example Olvance (olmesartan, blood pressure) and Oleanz (olanzapine, antipsychotic). DawaSafe flags these possible mix-ups. It is a research and decision-support tool, not medical advice." |
| 0:20-1:20 | **Prescription check**: upload a *synthetic* clean prescription with a known LASA brand (e.g. `rx_0001.jpg`, which has Indozid), PaddleOCR selected | "We upload a photo of a printed prescription. PaddleOCR reads it on an ordinary laptop CPU in about a minute. Each medicine is matched to the brand catalogue, and Indozid is flagged as a known confusion with Indocid: a published Indian look-alike pair. The app says what each drug is, how risky a mix-up would be, and always asks the user to confirm with the doctor or pharmacist." |
| 1:20-1:50 | Same tab, switch to **Type brand names**: `Uloric 100mg`, `Pionorm 30`, `Tab. Telma-AM 40mg` | "Names can also be typed. For Uloric 100mg the app uses the strength as a clue: 100 mg exists for Uloric but not for Ulotric, so the printed brand is the more likely one. When the clues cannot decide, the app says 'Uncertain: both are possible' instead of guessing. Telma-AM shows a brand-extension pair, Telma-AM versus Telma-H." |
| 1:50-2:00 | **Strip check** tab | "Comparing the prescription with the strip actually received is planned for future work." |
| 2:00-2:50 | **Regulator mode**: proposed name `Olvanse`, ingredients `olmesartan medoxomil`; then `Insugen X` with `insulin` | "Regulators can screen a proposed brand name before approval, like the US FDA's name screening. Olvanse is very close to Olvance, but both contain olmesartan, so the danger is low. A proposed insulin brand close to existing insulin brands and to unrelated drugs is flagged Critical, with plain-English reasons: shared spelling, same sound, Indian pronunciation." |
| 2:50-3:45 | **Market dashboard**: headline numbers, threshold chart, Critical filter, brand-name search | "Across the Indian market, the strict count is 138,373 confusable brand-name pairs with different drugs, 9,454 of them involving a high-alert medicine. The chart shows how the count depends on the threshold. 27,579 brand stems sell different drugs under brand extensions, and 2,186 brand names are used by different companies for unrelated drugs: exactly what CDSCO's 2026 consultation on brand-name extensions is about." |
| 3:45-4:00 | Back to the disclaimer | "DawaSafe supports pharmacists, patients and regulators; it never tells anyone to switch or stop a medicine. Always confirm with your doctor or pharmacist." |

Checks before recording: run `python scripts/phase7_export_app_data.py` (local mode); warm up the app once
(the regulator index takes about 15 s the first time); close other programs (PaddleOCR needs about 1 GB of free
memory, and falls back to Tesseract otherwise).
