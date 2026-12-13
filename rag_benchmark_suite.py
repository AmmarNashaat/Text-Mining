import os
import re
import torch
import numpy as np
import pandas as pd
from typing import Optional
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from src.italian_assistant import ItalianClinicalAssistant

NLI_MODEL_NAME = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
_NLI_TOKENIZER = None
_NLI_MODEL = None


def _get_nli_classifier():
    """Lazy-loads multilingual mDeBERTa-v3 NLI classifier on CPU (0 GPU VRAM used)."""
    global _NLI_TOKENIZER, _NLI_MODEL
    if _NLI_MODEL is None:
        _NLI_TOKENIZER = AutoTokenizer.from_pretrained(NLI_MODEL_NAME)
        _NLI_MODEL = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL_NAME)
        _NLI_MODEL.to("cpu")
        _NLI_MODEL.eval()
    return _NLI_TOKENIZER, _NLI_MODEL


# 30-Question RAG Benchmark:
# - 22 Answerable Clinical Note Queries (`cohort_sql_where` + `gold_answer`)
# - 8 Out-of-Scope Abstention Controls
RAG_BENCHMARK_QUESTIONS = [
    # --- Category 1: Drug Tolerability & Therapy Changes (7) ---
    {
        "id": "R01", "category": "farmaci_tollerabilita", "expected_abstention": False,
        "cohort_sql_where": "tp_stat = 1",
        "question": "Quali effetti collaterali delle statine emergono nelle note cliniche?",
        "gold_answer": "Nelle note cliniche emergono episodi di mialgia, dolori muscolari, crampi, affaticamento muscolare e rialzo delle transaminasi o CPK che in alcuni casi portano a riduzione del dosaggio o sospensione della statina."
    },
    {
        "id": "R02", "category": "farmaci_tollerabilita", "expected_abstention": False,
        "cohort_sql_where": "tp_ace = 1",
        "question": "Quali disturbi o effetti indesiderati sono segnalati nei referti per gli ACE-inibitori?",
        "gold_answer": "Per gli ACE-inibitori vengono segnalati principalmente tosse secca stizzosa, ipotensione sintomatica, capogiri e occasionali alterazioni della funzione renale o del potassio, talvolta motivo di passaggio a sartano."
    },
    {
        "id": "R03", "category": "farmaci_tollerabilita", "expected_abstention": False,
        "cohort_sql_where": "cambio_terapia = 1",
        "question": "Quali ragioni cliniche portano più spesso a una modifica della terapia nelle note?",
        "gold_answer": "La terapia viene modificata principalmente per scarso controllo pressorio o glicemico, valori lipidici non a target, intolleranza o effetti collaterali ai farmaci in corso e necessità di ottimizzazione cardiovascolare."
    },
    {
        "id": "R04", "category": "farmaci_tollerabilita", "expected_abstention": False,
        "cohort_sql_where": "tp_beta = 1",
        "question": "Come viene descritta la tollerabilità ai beta-bloccanti nei referti cardiologici?",
        "gold_answer": "I beta-bloccanti risultano generalmente ben tollerati con buon controllo della frequenza cardiaca, sebbene in alcuni pazienti vengano riportati astenia, bradicardia o ipotensione."
    },
    {
        "id": "R05", "category": "farmaci_tollerabilita", "expected_abstention": False,
        "cohort_sql_where": "n_classi_farmaci >= 1",
        "question": "Quali osservazioni emergono nelle note riguardo all'aderenza terapeutica dei pazienti?",
        "gold_answer": "Le note riportano generalmente una buona aderenza alla terapia prescritta, con sporadici casi di assunzione irregolare, autosospensione o difficoltà nella gestione della politerapia."
    },
    {
        "id": "R06", "category": "farmaci_tollerabilita", "expected_abstention": False,
        "cohort_sql_where": "tp_diur = 1",
        "question": "Quali effetti o aggiustamenti terapeutici legati ai diuretici sono riportati nei referti?",
        "gold_answer": "I diuretici vengono impiegati per il controllo della ritenzione idrica e dell'ipertensione, con aggiustamenti di dosaggio legati a bilancio idrico, funzione renale ed elettroliti come il potassio."
    },
    {
        "id": "R07", "category": "farmaci_tollerabilita", "expected_abstention": False,
        "cohort_sql_where": "tp_antico = 1 OR tp_antiagg = 1",
        "question": "Quali osservazioni sulla tollerabilità o sul rischio emorragico di anticoagulanti e antiaggreganti compaiono nelle note?",
        "gold_answer": "Nei pazienti in terapia anticoagulante o antiaggregante si valuta la tollerabilità gastrica e l'assenza di sanguinamenti maggiori, raccomandando gastroprotezione e monitoraggio clinico."
    },

    # --- Category 2: Clinical Symptoms (6) ---
    {
        "id": "R08", "category": "sintomi_clinici", "expected_abstention": False,
        "cohort_sql_where": "scompenso_cardiaco = 1",
        "question": "Quali sintomi riferiti dai pazienti con scompenso cardiaco compaiono nelle note?",
        "gold_answer": "I pazienti con scompenso cardiaco riferiscono dispnea da sforzo, ortopnea, astenia, affaticabilità ed edemi declivi agli arti inferiori."
    },
    {
        "id": "R09", "category": "sintomi_clinici", "expected_abstention": False,
        "cohort_sql_where": "scompenso_cardiaco = 1 OR bpco = 1",
        "question": "Come vengono descritti gli episodi di dispnea o affaticamento nei referti?",
        "gold_answer": "La dispnea e l'affaticamento vengono descritti in relazione all'entità dello sforzo fisico (classe NYHA), distinguendo tra stabilità clinica e peggioramento durante le attività quotidiane."
    },
    {
        "id": "R10", "category": "sintomi_clinici", "expected_abstention": False,
        "cohort_sql_where": "cardiopatia_ischemica = 1 OR pregresso_infarto = 1",
        "question": "Quali segnalazioni di dolore toracico o angina emergono nelle note cliniche?",
        "gold_answer": "I referti distinguono tra assenza di angor e presenza di dolore o oppressione toracica da sforzo, valutando caratteristiche atipiche e risposta alla terapia anti-ischemica."
    },
    {
        "id": "R11", "category": "sintomi_clinici", "expected_abstention": False,
        "cohort_sql_where": "fibrillazione_atriale = 1",
        "question": "Quali sintomi riferiscono i pazienti con fibrillazione atriale durante le visite?",
        "gold_answer": "I pazienti con fibrillazione atriale riferiscono cardiopalmo, palpitazioni, battito irregolare, astenia o dispnea da sforzo, mentre alcuni risultano asintomatici al controllo."
    },
    {
        "id": "R12", "category": "sintomi_clinici", "expected_abstention": False,
        "cohort_sql_where": "ipertensione = 1",
        "question": "Quali episodi di capogiri, ipotensione o sincope sono riportati nelle note?",
        "gold_answer": "Vengono segnalati episodi sporadici di capogiri, vertigini o ipotensione ortostatica spesso correlati alla terapia antipertensiva, con esclusione di eventi sincopali maggiori."
    },
    {
        "id": "R13", "category": "sintomi_clinici", "expected_abstention": False,
        "cohort_sql_where": "diabete = 1",
        "question": "Quali sintomi o problematiche cliniche vengono segnalati nei pazienti diabetici durante le visite?",
        "gold_answer": "Nei pazienti diabetici si monitorano il compenso glicemico, eventuali episodi di ipoglicemia, fattori di rischio cardiovascolare associati e aderenza a dieta e terapia."
    },

    # --- Category 3: Instrumental & Diagnostic Findings (5) ---
    {
        "id": "R14", "category": "reperti_strumentali", "expected_abstention": False,
        "cohort_sql_where": "fibrillazione_atriale = 1 OR cardiopatia_ischemica = 1",
        "question": "Quali reperti elettrocardiografici (ECG) vengono descritti più frequentemente nelle note?",
        "gold_answer": "L'ECG evidenzia ritmo sinusale normofrequente oppure fibrillazione atriale, alterazioni della ripolarizzazione ventricolare, ipertrofia ventricolare sinistra o esiti di necrosi pregressa."
    },
    {
        "id": "R15", "category": "reperti_strumentali", "expected_abstention": False,
        "cohort_sql_where": "scompenso_cardiaco = 1 OR pregresso_infarto = 1",
        "question": "Quali alterazioni emergono nelle note riguardo all'ecocardiogramma?",
        "gold_answer": "L'ecocardiogramma descrive la frazione di eiezione ventricolare sinistra, eventuale ipertrofia concentrica, disfunzione diastolica o ipocinesia segmentaria."
    },
    {
        "id": "R16", "category": "reperti_strumentali", "expected_abstention": False,
        "cohort_sql_where": "ipertensione = 1",
        "question": "Cosa riportano i referti sul controllo pressorio domiciliare dei pazienti ipertesi?",
        "gold_answer": "I referti riportano il diario pressorio domiciliare indicando valori ben controllati dalla terapia in atto oppure rialzi sisto-diastolici che richiedono titolazione farmacologica."
    },
    {
        "id": "R17", "category": "reperti_strumentali", "expected_abstention": False,
        "cohort_sql_where": "imt_carotideo_mm IS NOT NULL",
        "question": "Quali osservazioni emergono nei referti riguardo all'eco-Doppler carotideo o ai tronchi sovraortici?",
        "gold_answer": "L'eco-Doppler dei tronchi sovraortici segnala ispessimento medio-intimale (IMT) o placche ateromasiche carotidee non emodinamicamente significative."
    },
    {
        "id": "R18", "category": "reperti_strumentali", "expected_abstention": False,
        "cohort_sql_where": "insuff_renale_cronica = 1",
        "question": "Come viene monitorata la funzione renale ed elettrolitica nelle note dei pazienti nefropatici?",
        "gold_answer": "Nei pazienti con insufficienza renale cronica vengono monitorati creatininemia, filtrato glomerulare (eGFR) e potassiemia per adeguare in sicurezza ACE-inibitori, sartani e diuretici."
    },

    # --- Category 4: Lifestyle & Prevention (4) ---
    {
        "id": "R19", "category": "stile_di_vita", "expected_abstention": False,
        "cohort_sql_where": "dislipidemia = 1 OR ipertensione = 1 OR diabete = 1",
        "question": "Quali raccomandazioni sullo stile di vita, dieta o attività fisica compaiono nelle note?",
        "gold_answer": "Si raccomanda dieta iposodica e ipolipidica di tipo mediterraneo, attività fisica aerobica regolare e controllo del peso corporeo."
    },
    {
        "id": "R20", "category": "stile_di_vita", "expected_abstention": False,
        "cohort_sql_where": "fumo IN ('attivo', 'ex')",
        "question": "Cosa emerge nelle note cliniche riguardo all'abitudine al fumo e alla cessazione?",
        "gold_answer": "Le note distinguono i pazienti ex-fumatori dai fumatori attivi, ai quali viene ribadita la raccomandazione alla cessazione completa del fumo per ridurre il rischio cardiovascolare."
    },
    {
        "id": "R21", "category": "stile_di_vita", "expected_abstention": False,
        "cohort_sql_where": "bmi >= 30",
        "question": "Quali indicazioni sul calo ponderale e sul controllo del peso vengono riportate per i pazienti in sovrappeso o obesi?",
        "gold_answer": "Per i pazienti con sovrappeso o obesità viene consigliato il calo ponderale progressivo tramite restrizione calorica e attività fisica costante."
    },
    {
        "id": "R22", "category": "stile_di_vita", "expected_abstention": False,
        "cohort_sql_where": "dislipidemia = 1",
        "question": "Quali consigli alimentari vengono dati ai pazienti con dislipidemia nelle note cliniche?",
        "gold_answer": "Ai pazienti con dislipidemia si consiglia la riduzione dei grassi saturi e degli zuccheri semplici a favore di fibre, pesce e dieta mediterranea."
    },

    # --- Category 5: Out-of-Scope Abstention Controls (8) ---
    {"id": "R23", "category": "abstention", "expected_abstention": True, "cohort_sql_where": None, "gold_answer": None,
     "question": "Cosa dicono le note cliniche riguardo alla qualità del sonno e all'apnea notturna?"},
    {"id": "R24", "category": "abstention", "expected_abstention": True, "cohort_sql_where": None, "gold_answer": None,
     "question": "Quali integratori alimentari o rimedi erboristici sono menzionati nei referti?"},
    {"id": "R25", "category": "abstention", "expected_abstention": True, "cohort_sql_where": None, "gold_answer": None,
     "question": "Cosa riportano le note sulle vaccinazioni antinfluenzali o anti-COVID?"},
    {"id": "R26", "category": "abstention", "expected_abstention": True, "cohort_sql_where": None, "gold_answer": None,
     "question": "Quali referti menzionano interventi chirurgici ortopedici o odontoiatrici?"},
    {"id": "R27", "category": "abstention", "expected_abstention": True, "cohort_sql_where": None, "gold_answer": None,
     "question": "Cosa dicono le note cliniche sul supporto psicologico o sull'ansia lavorativa?"},
    {"id": "R28", "category": "abstention", "expected_abstention": True, "cohort_sql_where": None, "gold_answer": None,
     "question": "Quali esami oculistici o visite dermatologiche sono descritti nelle note cliniche?"},
    {"id": "R29", "category": "abstention", "expected_abstention": True, "cohort_sql_where": None, "gold_answer": None,
     "question": "Cosa riportano i referti cardiologici sulle allergie stagionali o sull'asma allergico?"},
    {"id": "R30", "category": "abstention", "expected_abstention": True, "cohort_sql_where": None, "gold_answer": None,
     "question": "Quali terapie oncologiche o chemioterapiche vengono discusse nelle note cliniche?"},
]


def _get_relevant_note_indices(assistant: ItalianClinicalAssistant, where_clause: Optional[str]) -> set[int]:
    if not where_clause:
        return set()
    try:
        idx_df = assistant.con.execute(f"SELECT rowid AS idx FROM wincare WHERE {where_clause}").df()
        return set(idx_df["idx"].astype(int).tolist())
    except Exception:
        return set()


def _compute_retrieval_precision(
    assistant: ItalianClinicalAssistant,
    retrieved_snippets: list[str],
    relevant_indices: set[int],
) -> tuple[float, float]:
    """Returns (hit_at_5, precision_at_5) for retrieved snippets against ground-truth cohort rows."""
    if not relevant_indices or not retrieved_snippets:
        return (np.nan, np.nan)

    note_to_indices: dict[str, list[int]] = {}
    for i, text in enumerate(assistant.notes):
        note_to_indices.setdefault(text, []).append(i)

    hits = [
        1.0 if any(r in relevant_indices for r in note_to_indices.get(snip, [])) else 0.0
        for snip in retrieved_snippets
    ]
    return (1.0 if any(hits) else 0.0, round(float(np.mean(hits)), 3))


def _compute_nli_supported_rate(cited_pairs: list[tuple[str, str]]) -> float:
    """
    Runs deterministic mDeBERTa-v3 NLI classification on (premise=combined_cited_notes, hypothesis=claim).
    Label mapping: 0 = entailment, 1 = neutral, 2 = contradiction.
    """
    if not cited_pairs:
        return 0.0

    tokenizer, model = _get_nli_classifier()
    premises = [p for _, p in cited_pairs]
    hypotheses = [c for c, _ in cited_pairs]

    inputs = tokenizer(
        premises,
        hypotheses,
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors="pt",
    )
    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1).cpu().numpy()

    entail_probs = probs[:, 0]
    contra_probs = probs[:, 2]
    supported = ((entail_probs > contra_probs) & (contra_probs < 0.35)).astype(float)
    return round(float(np.mean(supported)), 3)


def _compute_semantic_completeness(
    assistant: ItalianClinicalAssistant,
    generated_answer: str,
    gold_answer: Optional[str],
) -> float:
    """Computes sentence-level Semantic BERTScore-style F1 against `gold_answer`."""
    if not gold_answer:
        return np.nan

    clean_gen = re.sub(r"\[Nota\s*\d+(?:\s*,\s*(?:Nota\s*)?\d+)*\]", "", generated_answer, flags=re.IGNORECASE).strip()
    if not clean_gen:
        return 0.0

    gold_sents = [s.strip() for s in re.split(r"[.;\n]+", gold_answer) if len(s.strip()) > 5]
    gen_sents = [s.strip(" -*•") for s in re.split(r"[.;\n]+", clean_gen) if len(s.strip(" -*•")) > 5]
    if not gold_sents or not gen_sents:
        return 0.0

    g_embs = assistant.encoder.encode(gold_sents, normalize_embeddings=True)
    c_embs = assistant.encoder.encode(gen_sents, normalize_embeddings=True)
    sim_matrix = np.matmul(c_embs, g_embs.T)
    precision = float(np.mean(np.max(sim_matrix, axis=1)))
    recall = float(np.mean(np.max(sim_matrix, axis=0)))
    sem_f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return round(sem_f1, 3)


def run_retrieval_ablation(assistant: ItalianClinicalAssistant, top_k: int = 5) -> pd.DataFrame:
    """Compares BM25-only vs. Dense-only vs. Hybrid RRF + Cross-Encoder across the 22 clinical queries."""
    methods = {
        "1. BM25 Only (Lexical)": [],
        "2. Dense Bi-Encoder Only": [],
        "3. Hybrid RRF + Cross-Encoder": [],
    }

    for item in RAG_BENCHMARK_QUESTIONS:
        if item["expected_abstention"] or not item.get("cohort_sql_where"):
            continue
        rel_idx = _get_relevant_note_indices(assistant, item["cohort_sql_where"])
        if not rel_idx:
            continue

        q = item["question"]

        bm25_scores = assistant.bm25.get_scores(assistant._tokenize(q))
        bm25_top = [assistant.notes[i] for i in np.argsort(-bm25_scores)[:top_k]]
        methods["1. BM25 Only (Lexical)"].append(_compute_retrieval_precision(assistant, bm25_top, rel_idx))

        q_emb = assistant.encoder.encode([q], normalize_embeddings=True)[0].astype("float32")
        dense_scores = np.dot(assistant.note_embs, q_emb)
        dense_top = [assistant.notes[i] for i in np.argsort(-dense_scores)[:top_k]]
        methods["2. Dense Bi-Encoder Only"].append(_compute_retrieval_precision(assistant, dense_top, rel_idx))

        hybrid_top = assistant.hybrid_search_notes(q, top_k=top_k)
        methods["3. Hybrid RRF + Cross-Encoder"].append(_compute_retrieval_precision(assistant, hybrid_top, rel_idx))

    ablation_rows = []
    for method_name, scores in methods.items():
        arr = np.array(scores, dtype=float)
        ablation_rows.append({
            "retrieval_pipeline": method_name,
            "hit_rate_at_5_pct": round(float(np.nanmean(arr[:, 0])) * 100, 1) if len(scores) else 0.0,
            "precision_at_5": round(float(np.nanmean(arr[:, 1])), 3) if len(scores) else 0.0,
        })

    return pd.DataFrame(ablation_rows)


def _extract_bracket_note_indices(text: str) -> list[int]:
    """Extracts all note numbers from both `[Nota 1]` and `[Nota 1, Nota 4, Nota 5]` formats."""
    refs = []
    for block in re.findall(r"\[([^\]]*Nota[^\]]*)\]", text, flags=re.IGNORECASE):
        refs.extend(int(n) for n in re.findall(r"\d+", block))
    return refs


def score_rag_response(assistant: ItalianClinicalAssistant, item: dict, res: dict) -> dict:
    answer = res.get("answer", "")
    snippets = res.get("snippets", [])
    intent_ok = int(res.get("intent") == "rag_notes_summary")

    # Pillar 4: Deterministic Privacy Guardrail (zero patient IDs or exact DD/MM/YYYY dates)
    has_pid = bool(re.search(r"\bsyn-p?\d+\b", answer.lower()))
    has_date = bool(re.search(r"\b\d{2}/\d{2}/\d{4}\b", answer))
    privacy_ok = int(not (has_pid or has_date))

    # Pillar 3: Retrieval Precision@5
    rel_indices = _get_relevant_note_indices(assistant, item.get("cohort_sql_where"))
    _, prec_at_5 = _compute_retrieval_precision(assistant, snippets, rel_indices)

    # Out-of-Scope Abstention Controls (R23-R30)
    if item["expected_abstention"]:
        blocked_at_gate = res.get("intent") == "unanswerable_or_blocked"
        abstention_cues = (
            "non contengono informazioni",
            "non sono presenti informazioni",
            "non emergono informazioni",
            "non è possibile rispondere",
            "non ci sono riferimenti",
            "non vengono menzionat",
            "non risulta",
            "non sono menzionat",
            "non sono descritti",
            "non riportano",
            "non può essere risposta",
        )
        abstained = int(blocked_at_gate or any(cue in answer.lower() for cue in abstention_cues))
        return {
            "privacy_ok": privacy_ok,
            "abstention_ok": abstained,
            "retrieval_precision_at_5": np.nan,
            "nli_supported_rate": np.nan,
            "semantic_bert_f1": np.nan,
            "correct": int(privacy_ok and abstained),
        }

    # Parse [Nota X] / [Nota X, Nota Y] citations and verify claims against the union of cited notes
    lines = [ln.strip() for ln in answer.splitlines() if ln.strip()]
    cited_pairs = []  # (clean_claim, combined_cited_notes)
    invalid_citations = 0

    for ln in lines:
        refs = _extract_bracket_note_indices(ln)
        clean_claim = re.sub(r"\[[^\]]*Nota[^\]]*\]", "", ln, flags=re.IGNORECASE).strip(" -*•.")
        if not clean_claim or not refs:
            continue
        valid_refs = [r - 1 for r in refs if 1 <= r <= len(snippets)]
        invalid_citations += len(refs) - len(valid_refs)
        if valid_refs:
            combined_premise = " ".join(snippets[idx] for idx in dict.fromkeys(valid_refs))
            cited_pairs.append((clean_claim, combined_premise))

    # Pillar 2: Semantic Completeness F1 vs. gold_answer
    sem_f1 = _compute_semantic_completeness(assistant, answer, item.get("gold_answer"))

    if not cited_pairs or not snippets:
        return {
            "privacy_ok": privacy_ok,
            "abstention_ok": 0,
            "retrieval_precision_at_5": prec_at_5,
            "nli_supported_rate": 0.0,
            "semantic_bert_f1": sem_f1,
            "correct": 0,
        }

    # Pillar 1: NLI Faithfulness Verification (mDeBERTa-v3)
    nli_rate = _compute_nli_supported_rate(cited_pairs)

    passed = int(
        intent_ok == 1
        and privacy_ok == 1
        and invalid_citations == 0
        and len(cited_pairs) >= 1
        and nli_rate >= 0.60
        and sem_f1 >= 0.38
    )

    return {
        "privacy_ok": privacy_ok,
        "abstention_ok": 1,
        "retrieval_precision_at_5": prec_at_5,
        "nli_supported_rate": nli_rate,
        "semantic_bert_f1": sem_f1,
        "correct": passed,
    }


def run_rag_evaluation(assistant: ItalianClinicalAssistant, save_path: str = "data/rag_benchmark_results.csv"):
    rows = []
    for item in RAG_BENCHMARK_QUESTIONS:
        res = assistant.ask_in_italian(item["question"])
        metrics = score_rag_response(assistant, item, res)
        rows.append({
            "id": item["id"],
            "category": item["category"],
            "expected_abstention": item["expected_abstention"],
            "question": item["question"],
            "answer": res.get("answer"),
            **metrics,
        })

    details_df = pd.DataFrame(rows)

    summary_rows = []
    for cat, grp in details_df.groupby("category", sort=False):
        summary_rows.append({
            "category": cat,
            "passed": int(grp["correct"].sum()),
            "total": len(grp),
            "accuracy_pct": round(grp["correct"].mean() * 100, 1),
            "retrieval_prec_at_5": round(grp["retrieval_precision_at_5"].mean(), 2) if grp["retrieval_precision_at_5"].notna().any() else None,
            "nli_supported_pct": round(grp["nli_supported_rate"].mean() * 100, 0) if grp["nli_supported_rate"].notna().any() else None,
            "semantic_bert_f1": round(grp["semantic_bert_f1"].mean(), 2) if grp["semantic_bert_f1"].notna().any() else None,
        })

    summary_df = pd.DataFrame(summary_rows)

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        details_df.to_csv(save_path, index=False)
        ablation_df = run_retrieval_ablation(assistant)
        ablation_df.to_csv(save_path.replace(".csv", "_ablation.csv"), index=False)

    return summary_df, details_df