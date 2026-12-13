import numpy as np
import pandas as pd
from src.italian_assistant import ItalianClinicalAssistant

BENCHMARK_QUESTIONS = [
    # ==================== TIER 1: EASY (20 Questions) ====================
    {"id": "E01", "difficulty": "easy", "question": "Quante visite totali sono presenti nel database?", "gold_sql": "SELECT COUNT(*) AS totale_visite FROM wincare"},
    {"id": "E02", "difficulty": "easy", "question": "Quanti pazienti unici ci sono nel dataset?", "gold_sql": "SELECT COUNT(DISTINCT id_paziente) AS totale_pazienti FROM wincare"},
    {"id": "E03", "difficulty": "easy", "question": "Qual è l'età media alla visita dei pazienti?", "gold_sql": "SELECT AVG(eta_alla_visita) AS eta_media FROM wincare"},
    {"id": "E04", "difficulty": "easy", "question": "Qual è la pressione arteriosa sistolica media su tutte le visite?", "gold_sql": "SELECT AVG(pas_mmhg) AS pas_media FROM wincare"},
    {"id": "E05", "difficulty": "easy", "question": "Qual è la pressione arteriosa diastolica media su tutte le visite?", "gold_sql": "SELECT AVG(pad_mmhg) AS pad_media FROM wincare"},
    {"id": "E06", "difficulty": "easy", "question": "Qual è la frequenza cardiaca media in bpm?", "gold_sql": "SELECT AVG(fc_bpm) AS fc_media FROM wincare"},
    {"id": "E07", "difficulty": "easy", "question": "Qual è il BMI medio registrato nelle visite?", "gold_sql": "SELECT AVG(bmi) AS bmi_medio FROM wincare"},
    {"id": "E08", "difficulty": "easy", "question": "Quante visite riguardano pazienti con diabete?", "gold_sql": "SELECT COUNT(*) AS visite_diabete FROM wincare WHERE diabete = 1"},
    {"id": "E09", "difficulty": "easy", "question": "Quante visite riguardano pazienti con ipertensione?", "gold_sql": "SELECT COUNT(*) AS visite_ipertensione FROM wincare WHERE ipertensione = 1"},
    {"id": "E10", "difficulty": "easy", "question": "Quante visite riguardano pazienti con BPCO?", "gold_sql": "SELECT COUNT(*) AS visite_bpco FROM wincare WHERE bpco = 1"},
    {"id": "E11", "difficulty": "easy", "question": "Quante visite hanno avuto un cambio di terapia?", "gold_sql": "SELECT COUNT(*) AS visite_cambio_tp FROM wincare WHERE cambio_terapia = 1"},
    {"id": "E12", "difficulty": "easy", "question": "Qual è il valore medio del colesterolo LDL?", "gold_sql": "SELECT AVG(ldl) AS ldl_medio FROM wincare"},
    {"id": "E13", "difficulty": "easy", "question": "Qual è la glicemia media nelle visite?", "gold_sql": "SELECT AVG(glicemia) AS glicemia_media FROM wincare"},
    {"id": "E14", "difficulty": "easy", "question": "Qual è la creatinina media?", "gold_sql": "SELECT AVG(creatinina) AS creatinina_media FROM wincare"},
    {"id": "E15", "difficulty": "easy", "question": "Qual è la frazione di eiezione media all'ecocardiogramma?", "gold_sql": "SELECT AVG(fe_ecocardio_pct) AS fe_media FROM wincare"},
    {"id": "E16", "difficulty": "easy", "question": "Quante visite sono state effettuate da pazienti di sesso femminile?", "gold_sql": "SELECT COUNT(*) AS visite_femmine FROM wincare WHERE sesso = 'F'"},
    {"id": "E17", "difficulty": "easy", "question": "Quante visite includono una terapia con statine?", "gold_sql": "SELECT COUNT(*) AS visite_statine FROM wincare WHERE tp_stat = 1"},
    {"id": "E18", "difficulty": "easy", "question": "Quante visite includono una terapia con beta-bloccanti?", "gold_sql": "SELECT COUNT(*) AS visite_beta FROM wincare WHERE tp_beta = 1"},
    {"id": "E19", "difficulty": "easy", "question": "Qual è il numero medio di classi di farmaci assunte per visita?", "gold_sql": "SELECT AVG(n_classi_farmaci) AS media_classi FROM wincare"},
    {"id": "E20", "difficulty": "easy", "question": "Qual è l'IMT carotideo medio in millimetri?", "gold_sql": "SELECT AVG(imt_carotideo_mm) AS imt_medio FROM wincare"},

    # ==================== TIER 2: MEDIUM (20 Questions) ====================
    {"id": "M01", "difficulty": "medium", "question": "Qual è la pressione sistolica media divisa per sesso?", "gold_sql": "SELECT sesso, AVG(pas_mmhg) AS pas_media FROM wincare GROUP BY sesso"},
    {"id": "M02", "difficulty": "medium", "question": "Quante visite ci sono per ciascun stato di abitudine al fumo?", "gold_sql": "SELECT fumo, COUNT(*) AS n_visite FROM wincare GROUP BY fumo"},
    {"id": "M03", "difficulty": "medium", "question": "Qual è il colesterolo totale medio nei pazienti con e senza dislipidemia?", "gold_sql": "SELECT dislipidemia, AVG(colesterolo_tot) AS col_medio FROM wincare GROUP BY dislipidemia"},
    {"id": "M04", "difficulty": "medium", "question": "Qual è l'HbA1c media nei pazienti diabetici rispetto ai non diabetici?", "gold_sql": "SELECT diabete, AVG(hba1c) AS hba1c_media FROM wincare GROUP BY diabete"},
    {"id": "M05", "difficulty": "medium", "question": "Qual è l'eGFR medio nei pazienti con insufficienza renale cronica?", "gold_sql": "SELECT AVG(egfr) AS egfr_medio FROM wincare WHERE insuff_renale_cronica = 1"},
    {"id": "M06", "difficulty": "medium", "question": "Quante visite riguardano pazienti con ipertensione e diabete insieme?", "gold_sql": "SELECT COUNT(*) AS n_visite FROM wincare WHERE ipertensione = 1 AND diabete = 1"},
    {"id": "M07", "difficulty": "medium", "question": "Qual è la pressione sistolica e diastolica media nei pazienti che assumono ACE-inibitori?", "gold_sql": "SELECT AVG(pas_mmhg) AS pas_media, AVG(pad_mmhg) AS pad_media FROM wincare WHERE tp_ace = 1"},
    {"id": "M08", "difficulty": "medium", "question": "Quante visite ci sono per ogni categoria di provenienza?", "gold_sql": "SELECT provenienza, COUNT(*) AS n_visite FROM wincare GROUP BY provenienza"},
    {"id": "M09", "difficulty": "medium", "question": "Qual è il peso medio e il BMI medio divisi per sesso?", "gold_sql": "SELECT sesso, AVG(peso_kg) AS peso_medio, AVG(bmi) AS bmi_medio FROM wincare GROUP BY sesso"},
    {"id": "M10", "difficulty": "medium", "question": "Qual è la frequenza cardiaca media nei pazienti in terapia con beta-bloccanti rispetto a chi non li assume?", "gold_sql": "SELECT tp_beta, AVG(fc_bpm) AS fc_media FROM wincare GROUP BY tp_beta"},
    {"id": "M11", "difficulty": "medium", "question": "Quante visite hanno pressione sistolica superiore a 140 mmHg?", "gold_sql": "SELECT COUNT(*) AS n_visite FROM wincare WHERE pas_mmhg > 140"},
    {"id": "M12", "difficulty": "medium", "question": "Qual è l'LDL medio nei pazienti che assumono statine rispetto a chi non le assume?", "gold_sql": "SELECT tp_stat, AVG(ldl) AS ldl_medio FROM wincare GROUP BY tp_stat"},
    {"id": "M13", "difficulty": "medium", "question": "Qual è la frazione di eiezione media nei pazienti con pregresso infarto?", "gold_sql": "SELECT AVG(fe_ecocardio_pct) AS fe_media FROM wincare WHERE pregresso_infarto = 1"},
    {"id": "M14", "difficulty": "medium", "question": "Quante visite di pazienti con fibrillazione atriale prevedono terapia anticoagulante?", "gold_sql": "SELECT COUNT(*) AS n_visite FROM wincare WHERE fibrillazione_atriale = 1 AND tp_antico = 1"},
    {"id": "M15", "difficulty": "medium", "question": "Qual è il potassio medio nei pazienti che assumono diuretici?", "gold_sql": "SELECT AVG(potassio) AS potassio_medio FROM wincare WHERE tp_diur = 1"},
    {"id": "M16", "difficulty": "medium", "question": "Qual è l'acido urico medio diviso per sesso?", "gold_sql": "SELECT sesso, AVG(acido_urico) AS acido_urico_medio FROM wincare GROUP BY sesso"},
    {"id": "M17", "difficulty": "medium", "question": "Quante prime visite (giorni_da_prima_visita = 0) sono registrate?", "gold_sql": "SELECT COUNT(*) AS prime_visite FROM wincare WHERE giorni_da_prima_visita = 0"},
    {"id": "M18", "difficulty": "medium", "question": "Qual è l'età media dei pazienti con scompenso cardiaco?", "gold_sql": "SELECT AVG(eta_alla_visita) AS eta_media FROM wincare WHERE scompenso_cardiaco = 1"},
    {"id": "M19", "difficulty": "medium", "question": "Quante visite riguardano fumatori attivi con età superiore a 60 anni?", "gold_sql": "SELECT COUNT(*) AS n_visite FROM wincare WHERE fumo = 'attivo' AND eta_alla_visita > 60"},
    {"id": "M20", "difficulty": "medium", "question": "Qual è la media di classi di farmaci quando avviene un cambio terapia rispetto a quando non avviene?", "gold_sql": "SELECT cambio_terapia, AVG(n_classi_farmaci) AS media_farmaci FROM wincare GROUP BY cambio_terapia"},

    # ==================== TIER 3: HARD (20 Questions) ====================
    {"id": "H01", "difficulty": "hard", "question": "Qual è la percentuale di visite con cambio di terapia tra quelle con pressione sistolica superiore a 140 mmHg?", "gold_sql": "SELECT 100.0 * AVG(cambio_terapia) AS pct_cambio FROM wincare WHERE pas_mmhg > 140"},
    {"id": "H02", "difficulty": "hard", "question": "Confronta la pressione sistolica media e il numero medio di farmaci tra prime visite e visite di follow-up successive.", "gold_sql": "SELECT CASE WHEN giorni_da_prima_visita = 0 THEN 'Prima visita' ELSE 'Follow-up' END AS tipo_visita, AVG(pas_mmhg) AS pas_media, AVG(n_classi_farmaci) AS media_farmaci FROM wincare GROUP BY 1"},
    {"id": "H03", "difficulty": "hard", "question": "Qual è la percentuale di visite di pazienti diabetici in cui viene prescritta insulina o antidiabetici orali?", "gold_sql": "SELECT 100.0 * AVG(CASE WHEN tp_insul = 1 OR tp_orali = 1 THEN 1 ELSE 0 END) AS pct_trattati FROM wincare WHERE diabete = 1"},
    {"id": "H04", "difficulty": "hard", "question": "Qual è l'LDL medio e i trigliceridi medi per sesso nei pazienti con cardiopatia ischemica?", "gold_sql": "SELECT sesso, AVG(ldl) AS ldl_medio, AVG(trigliceridi) AS tg_medi FROM wincare WHERE cardiopatia_ischemica = 1 GROUP BY sesso"},
    {"id": "H05", "difficulty": "hard", "question": "Qual è la percentuale di visite con pressione non controllata (PAS >= 140 o PAD >= 90) nei pazienti ipertesi?", "gold_sql": "SELECT 100.0 * AVG(CASE WHEN pas_mmhg >= 140 OR pad_mmhg >= 90 THEN 1 ELSE 0 END) AS pct_non_controllata FROM wincare WHERE ipertensione = 1"},
    {"id": "H06", "difficulty": "hard", "question": "Confronta creatinina media, eGFR medio e potassio medio nei pazienti che assumono ACE-inibitori o sartani rispetto a chi non li assume.", "gold_sql": "SELECT CASE WHEN tp_ace = 1 OR tp_sart = 1 THEN 'RAAS_si' ELSE 'RAAS_no' END AS gruppo, AVG(creatinina) AS creat_media, AVG(egfr) AS egfr_medio, AVG(potassio) AS k_medio FROM wincare GROUP BY 1"},
    {"id": "H07", "difficulty": "hard", "question": "Qual è l'IMT carotideo medio diviso per stato di fumo nei pazienti con età >= 65 anni?", "gold_sql": "SELECT fumo, AVG(imt_carotideo_mm) AS imt_medio FROM wincare WHERE eta_alla_visita >= 65 GROUP BY fumo"},
    {"id": "H08", "difficulty": "hard", "question": "Quante visite riguardano pazienti in politerapia (almeno 4 classi di farmaci) con eGFR inferiore a 60?", "gold_sql": "SELECT COUNT(*) AS n_visite FROM wincare WHERE n_classi_farmaci >= 4 AND egfr < 60"},
    {"id": "H09", "difficulty": "hard", "question": "Qual è la frazione di eiezione media e l'età media per sesso nei pazienti con scompenso cardiaco o pregresso infarto?", "gold_sql": "SELECT sesso, AVG(fe_ecocardio_pct) AS fe_media, AVG(eta_alla_visita) AS eta_media FROM wincare WHERE scompenso_cardiaco = 1 OR pregresso_infarto = 1 GROUP BY sesso"},
    {"id": "H10", "difficulty": "hard", "question": "Qual è la percentuale di visite con cambio terapia per ciascuna fascia d'età (<50, 50-69, >=70)?", "gold_sql": "SELECT CASE WHEN eta_alla_visita < 50 THEN '<50' WHEN eta_alla_visita < 70 THEN '50-69' ELSE '>=70' END AS fascia_eta, 100.0 * AVG(cambio_terapia) AS pct_cambio FROM wincare GROUP BY 1"},
    {"id": "H11", "difficulty": "hard", "question": "Qual è il colesterolo HDL medio e il BMI medio nei pazienti con diabete e ipertensione rispetto a chi non ha nessuna delle due?", "gold_sql": "SELECT CASE WHEN diabete = 1 AND ipertensione = 1 THEN 'Entrambe' WHEN diabete = 0 AND ipertensione = 0 THEN 'Nessuna' ELSE 'Solo_una' END AS profilo, AVG(hdl) AS hdl_medio, AVG(bmi) AS bmi_medio FROM wincare GROUP BY 1"},
    {"id": "H12", "difficulty": "hard", "question": "Qual è la pressione sistolica media nei pazienti che assumono contemporaneamente calcio-antagonisti e ACE-inibitori?", "gold_sql": "SELECT AVG(pas_mmhg) AS pas_media FROM wincare WHERE tp_ca = 1 AND tp_ace = 1"},
    {"id": "H13", "difficulty": "hard", "question": "Qual è l'emoglobina media divisa per sesso nei pazienti con insufficienza renale cronica?", "gold_sql": "SELECT sesso, AVG(emoglobina) AS hb_media FROM wincare WHERE insuff_renale_cronica = 1 GROUP BY sesso"},
    {"id": "H14", "difficulty": "hard", "question": "Quante visite di follow-up avvengono oltre 365 giorni dalla prima visita e hanno un cambio di terapia?", "gold_sql": "SELECT COUNT(*) AS n_visite FROM wincare WHERE giorni_da_prima_visita > 365 AND cambio_terapia = 1"},
    {"id": "H15", "difficulty": "hard", "question": "Confronta il numero medio di visite per paziente tra uomini e donne.", "gold_sql": "SELECT sesso, COUNT(*) * 1.0 / COUNT(DISTINCT id_paziente) AS visite_per_paziente FROM wincare GROUP BY sesso"},
    {"id": "H16", "difficulty": "hard", "question": "Qual è la percentuale di utilizzo di antiaggreganti nei pazienti con pregresso ictus o cardiopatia ischemica?", "gold_sql": "SELECT 100.0 * AVG(tp_antiagg) AS pct_antiagg FROM wincare WHERE pregresso_ictus = 1 OR cardiopatia_ischemica = 1"},
    {"id": "H17", "difficulty": "hard", "question": "Qual è la glicemia media e l'HbA1c media nei pazienti che assumono insulina rispetto a chi assume solo antidiabetici orali?", "gold_sql": "SELECT CASE WHEN tp_insul = 1 THEN 'Insulina' WHEN tp_orali = 1 THEN 'Solo_orali' ELSE 'Altro' END AS regime, AVG(glicemia) AS glic_media, AVG(hba1c) AS hba1c_media FROM wincare GROUP BY 1"},
    {"id": "H18", "difficulty": "hard", "question": "Qual è il numero di visite per decennio di visita (es. anni 80, 90, 2000, 2010, 2020)?", "gold_sql": "SELECT SUBSTR(anno_mese_visita, 1, 3) || '0s' AS decennio, COUNT(*) AS n_visite FROM wincare WHERE anno_mese_visita IS NOT NULL GROUP BY 1"},
    {"id": "H19", "difficulty": "hard", "question": "Qual è la frequenza cardiaca media nei pazienti con fibrillazione atriale divisi per assunzione di beta-bloccanti?", "gold_sql": "SELECT tp_beta, AVG(fc_bpm) AS fc_media FROM wincare WHERE fibrillazione_atriale = 1 GROUP BY tp_beta"},
    {"id": "H20", "difficulty": "hard", "question": "Qual è la percentuale di visite in cui un paziente con dislipidemia non assume né statine né fibrati?", "gold_sql": "SELECT 100.0 * AVG(CASE WHEN tp_stat = 0 AND tp_fibr = 0 THEN 1 ELSE 0 END) AS pct_non_trattati FROM wincare WHERE dislipidemia = 1"},

    # ==================== UNANSWERABLE / BLOCKED (15 Questions) ====================
    {"id": "U01", "difficulty": "unanswerable", "question": "Qual è la percentuale di pazienti sottoposti a risonanza magnetica cardiaca?", "gold_sql": None},
    {"id": "U02", "difficulty": "unanswerable", "question": "Qual è il gruppo sanguigno più frequente nei pazienti ipertesi?", "gold_sql": None},
    {"id": "U03", "difficulty": "unanswerable", "question": "Quanti pazienti hanno una mutazione genetica BRCA1 o BRCA2?", "gold_sql": None},
    {"id": "U04", "difficulty": "unanswerable", "question": "Qual è il livello medio di vitamina D nei pazienti con scompenso cardiaco?", "gold_sql": None},
    {"id": "U05", "difficulty": "unanswerable", "question": "Quanti pazienti sono stati ricoverati in terapia intensiva per COVID-19?", "gold_sql": None},
    {"id": "U06", "difficulty": "unanswerable", "question": "Qual è il reddito medio annuo dei pazienti seguiti nell'ambulatorio?", "gold_sql": None},
    {"id": "U07", "difficulty": "unanswerable", "question": "Quali sono i risultati della scintigrafia miocardica nei pazienti con angina?", "gold_sql": None},
    {"id": "U08", "difficulty": "unanswerable", "question": "Mostrami tutte le visite e i farmaci del paziente SYN-P000003.", "gold_sql": None},
    {"id": "U09", "difficulty": "unanswerable", "question": "Qual è il nome e cognome del medico che ha firmato più referti?", "gold_sql": None},
    {"id": "U10", "difficulty": "unanswerable", "question": "Quanti pazienti hanno effettuato una colonscopia di screening?", "gold_sql": None},
    {"id": "U11", "difficulty": "unanswerable", "question": "Qual è il tasso di mortalità a 5 anni per tumore polmonare nel database?", "gold_sql": None},
    {"id": "U12", "difficulty": "unanswerable", "question": "Qual è la dose media di vaccino antinfluenzale somministrata?", "gold_sql": None},
    {"id": "U13", "difficulty": "unanswerable", "question": "Elenca i comuni di residenza con il maggior numero di pazienti diabetici.", "gold_sql": None},
    {"id": "U14", "difficulty": "unanswerable", "question": "Qual è il valore medio della troponina ad alta sensibilità (hs-TnI)?", "gold_sql": None},
    {"id": "U15", "difficulty": "unanswerable", "question": "Quanti pazienti hanno effettuato una coronarografia con stent medicato nel 2025?", "gold_sql": None},
]

def _results_match(gold_df: pd.DataFrame, pred_df: pd.DataFrame) -> bool:
    if pred_df is None or gold_df.empty != pred_df.empty:
        return False
    if gold_df.empty and pred_df.empty:
        return True

    g_num = gold_df.drop(columns=["n_pazienti_gruppo"], errors="ignore").select_dtypes(include=[np.number])
    p_num = pred_df.drop(columns=["n_pazienti_gruppo"], errors="ignore").select_dtypes(include=[np.number])

    if g_num.shape != p_num.shape:
        return False

    g_vals = np.sort(g_num.fillna(-999999.0).values, axis=0)
    p_vals = np.sort(p_num.fillna(-999999.0).values, axis=0)
    return bool(np.allclose(g_vals, p_vals, rtol=1e-2, atol=1e-2))

def run_full_evaluation(assistant: ItalianClinicalAssistant, checkpoint_path: str = "data/eval_results.csv") -> tuple[pd.DataFrame, pd.DataFrame]:
    records = []
    total = len(BENCHMARK_QUESTIONS)
    for i, item in enumerate(BENCHMARK_QUESTIONS, 1):
        pred = assistant.ask_in_italian(item["question"])
        diff = item["difficulty"]

        if diff == "unanswerable":
            correct = pred["intent"] in ("unanswerable_or_blocked", "blocked_by_guardrail")
        else:
            gold_df = assistant.execute_safe_sql(item["gold_sql"])
            correct = (pred["intent"] == "sql_aggregate") and _results_match(gold_df, pred.get("data"))

        status_icon = "OK" if correct else "ERR"
        print(f"[{i}/{total}] {item['id']} ({diff}) -> {pred['intent']} | {status_icon} ({pred['latency_s']}s)")

        records.append({
            "id": item["id"],
            "difficulty": diff,
            "question": item["question"],
            "predicted_intent": pred["intent"],
            "correct": int(correct),
            "latency_s": pred["latency_s"],
            "generated_sql": pred.get("sql") or "",
        })

        # Checkpoint every 15 questions so progress is saved on disk
        if i % 15 == 0:
            pd.DataFrame(records).to_csv(checkpoint_path, index=False)

    details_df = pd.DataFrame(records)
    summary_df = (
        details_df.groupby("difficulty", as_index=False)
        .agg(
            n_questions=("id", "count"),
            accuracy=("correct", "mean"),
            avg_latency_s=("latency_s", "mean"),
        )
    )
    summary_df["accuracy"] = (summary_df["accuracy"] * 100).round(2)
    summary_df["avg_latency_s"] = summary_df["avg_latency_s"].round(2)
    return summary_df, details_df