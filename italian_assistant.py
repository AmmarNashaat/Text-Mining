import os
import re
import time
import difflib
import duckdb
import ollama
import sqlglot
from sqlglot import exp
import numpy as np
import pandas as pd
from typing import Literal, Optional, List
from pydantic import BaseModel
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder
from src.preprocessing import SLM_MODEL_NAME, EMBED_MODEL_NAME

RERANK_MODEL_NAME = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"


# Step 1 Schema: Lightweight Intent & Schema Gate
class IntentDecision(BaseModel):
    intent: Literal["sql_aggregate", "rag_notes_summary", "unanswerable_or_blocked"]
    columns_needed: List[str] = []
    rag_search_query: Optional[str] = None
    refusal_reason: Optional[str] = None


# Step 2 Schema: Dedicated SQL Generator
class SQLGeneration(BaseModel):
    sql_query: Optional[str] = None
    unanswerable_reason: Optional[str] = None


# De-identified columns exposed to SQL (excludes municipality, exact birth year, and exact visit day)
SAFE_SQL_COLUMNS = [
    "anno_mese_visita", "giorni_da_prima_visita", "sesso", "eta_alla_visita",
    "provenienza", "pas_mmhg", "pad_mmhg", "fc_bpm", "peso_kg", "altezza_cm", "bmi", "fumo",
    "ipertensione", "diabete", "dislipidemia", "cardiopatia_ischemica", "pregresso_infarto",
    "fibrillazione_atriale", "scompenso_cardiaco", "insuff_renale_cronica", "pregresso_ictus", "bpco",
    "tp_diur", "tp_beta", "tp_ace", "tp_sart", "tp_ca", "tp_alfa", "tp_stat", "tp_antiagg",
    "tp_antico", "tp_antiar", "tp_orali", "tp_insul", "tp_fibr", "n_classi_farmaci", "cambio_terapia",
    "colesterolo_tot", "ldl", "hdl", "trigliceridi", "glicemia", "hba1c", "creatinina", "egfr",
    "potassio", "emoglobina", "acido_urico", "fe_ecocardio_pct", "imt_carotideo_mm"
]

ALLOWED_SQL_COLS_SET = set(SAFE_SQL_COLUMNS) | {"id_paziente"}

ITALIAN_COL_ALIASES = {
    "statine": "tp_stat",
    "statina": "tp_stat",
    "diuretici": "tp_diur",
    "diuretico": "tp_diur",
    "anticoagulanti": "tp_antico",
    "anticoagulante": "tp_antico",
    "antiaggreganti": "tp_antiagg",
    "antiaggregante": "tp_antiagg",
    "sartani": "tp_sart",
    "sartano": "tp_sart",
    "fibrati": "tp_fibr",
    "fibrato": "tp_fibr",
    "insulina": "tp_insul",
    "antidiabetici_orali": "tp_orali",
    "beta_bloccanti": "tp_beta",
    "ace_inibitori": "tp_ace",
    "calcio_antagonisti": "tp_ca",
    "alfa_bloccanti": "tp_alfa",
    "antiaritmici": "tp_antiar",
    "colesterolo_ldl": "ldl",
    "colesterolo_hdl": "hdl",
    "colesterolo_totale": "colesterolo_tot",
}

SCHEMA_DESCRIPTION = """
Tabella SQL: wincare (ogni riga = 1 visita cardiologica)
Colonne disponibili:
- Identificativo e visita: id_paziente (usare SOLO dentro COUNT(DISTINCT id_paziente) o GROUP BY id_paziente in una CTE), anno_mese_visita (VARCHAR 'YYYY-MM', es. '2018-05'), giorni_da_prima_visita (INT: 0 = prima visita, >0 = follow-up), sesso ('M' o 'F'), eta_alla_visita (INT), provenienza (canale invio clinico, NON comune di residenza), fumo ('no', 'attivo', 'ex')
- Parametri vitali: pas_mmhg (pressione sistolica), pad_mmhg (pressione diastolica), fc_bpm (frequenza cardiaca), peso_kg (FLOAT), altezza_cm (INT), bmi (FLOAT)
- Diagnosi binarie (0 = no, 1 = sì): ipertensione, diabete, dislipidemia, cardiopatia_ischemica, pregresso_infarto, fibrillazione_atriale, scompenso_cardiaco, insuff_renale_cronica, pregresso_ictus, bpco
- Classi farmacologiche binarie (0 = no, 1 = sì): tp_diur (diuretici), tp_beta (beta-bloccanti), tp_ace (ACE-inibitori), tp_sart (sartani), tp_ca (calcio-antagonisti), tp_alfa (alfa-bloccanti), tp_stat (statine), tp_antiagg (antiaggreganti), tp_antico (anticoagulanti), tp_antiar (antiaritmici), tp_orali (antidiabetici orali), tp_insul (insulina), tp_fibr (fibrati)
- Riepilogo terapia: n_classi_farmaci (INT: numero totale di classi di farmaci assunte nella visita), cambio_terapia (0 = invariata, 1 = modificata)
- Esami e strumentale: colesterolo_tot (colesterolo totale), ldl (colesterolo LDL), hdl (colesterolo HDL), trigliceridi, glicemia, hba1c (emoglobina glicata già in %), creatinina, egfr, potassio, emoglobina, acido_urico, fe_ecocardio_pct (frazione di eiezione già in %, NON moltiplicare per 100), imt_carotideo_mm (spessore intima-media carotideo)
"""


class ItalianClinicalAssistant:
    def __init__(
        self,
        df: pd.DataFrame,
        embed_model_name: str = EMBED_MODEL_NAME,
        rerank_model_name: str = RERANK_MODEL_NAME,
        emb_cache_path: str = "data/note_embs.npy",
    ):
        # Keep bi-encoder & multilingual cross-encoder on CPU so 100% of RTX 4050 VRAM stays free for Ollama
        self.encoder = SentenceTransformer(embed_model_name, device="cpu")
        self.reranker = CrossEncoder(rerank_model_name, device="cpu")
        self.ollama_client = ollama.Client(timeout=60.0)

        # Create in-memory DuckDB table with external filesystem access disabled
        self.con = duckdb.connect(database=":memory:")
        internal_cols = ["id_paziente"] + [c for c in SAFE_SQL_COLUMNS if c in df.columns]
        self.con.register("raw_df", df[internal_cols])
        self.con.execute("CREATE TABLE wincare AS SELECT * FROM raw_df")
        self.con.unregister("raw_df")
        self.con.execute("SET enable_external_access = false")

        # Build Hybrid Search Index (BM25 + Dense Embeddings with disk cache)
        self.notes = df["nota_clinica"].fillna("").tolist()
        tokenized_corpus = [self._tokenize(n) for n in self.notes]
        self.bm25 = BM25Okapi(tokenized_corpus)

        if os.path.exists(emb_cache_path):
            cached = np.load(emb_cache_path)
            if cached.shape[0] == len(self.notes):
                self.note_embs = cached.astype("float32")
            else:
                self.note_embs = self._encode_and_cache(emb_cache_path)
        else:
            self.note_embs = self._encode_and_cache(emb_cache_path)

    def _encode_and_cache(self, cache_path: str) -> np.ndarray:
        embs = self.encoder.encode(
            self.notes, normalize_embeddings=True, show_progress_bar=False
        ).astype("float32")
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        np.save(cache_path, embs)
        return embs

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return re.findall(r"[a-zàèéìòù0-9]+", text.lower())

    @staticmethod
    def _find_top_level_from(sql: str) -> int:
        depth = 0
        i = 0
        n = len(sql)
        while i < n:
            ch = sql[i]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth = max(0, depth - 1)
            elif depth == 0 and re.match(r"\bFROM\b", sql[i:], flags=re.IGNORECASE):
                if i == 0 or not (sql[i - 1].isalnum() or sql[i - 1] == "_"):
                    return i
            i += 1
        return -1

    # --- Semantic SQL AST Validation & Auto-Repair via sqlglot ---
    @staticmethod
    def _repair_sql_ast(sql: str) -> str:
        try:
            tree = sqlglot.parse_one(sql, read="duckdb")
        except Exception:
            return sql

        # Fix common 7B table typo 'wicare' -> 'wincare' across the entire AST (including CTEs)
        for tbl in tree.find_all(exp.Table):
            if tbl.name.lower() == "wicare":
                tbl.set("this", exp.Identifier(this="wincare", quoted=False))

        # Auto-map Italian drug/lipid column names (e.g. 'statine' -> 'tp_stat') anywhere in the AST
        for col in tree.find_all(exp.Column):
            c_low = col.name.lower()
            if c_low in ITALIAN_COL_ALIASES:
                col.set("this", exp.Identifier(this=ITALIAN_COL_ALIASES[c_low], quoted=False))

        if not isinstance(tree, exp.Select):
            return tree.sql(dialect="duckdb")

        binary_flags = {
            "ipertensione", "diabete", "dislipidemia", "cardiopatia_ischemica",
            "pregresso_infarto", "fibrillazione_atriale", "scompenso_cardiaco",
            "insuff_renale_cronica", "pregresso_ictus", "bpco",
            "tp_diur", "tp_beta", "tp_ace", "tp_sart", "tp_ca", "tp_alfa",
            "tp_stat", "tp_antiagg", "tp_antico", "tp_antiar", "tp_orali",
            "tp_insul", "tp_fibr", "cambio_terapia"
        }

        def _rewrite_expressions(node: exp.Expression) -> exp.Expression:
            # Rule 1: Fix binary flag addition (e.g. tp_ace + tp_sart -> OR boolean)
            if isinstance(node, exp.Add) and isinstance(node.left, exp.Column) and isinstance(node.right, exp.Column):
                l_name, r_name = node.left.name.lower(), node.right.name.lower()
                if l_name in binary_flags and r_name in binary_flags:
                    return sqlglot.parse_one(
                        f"CASE WHEN ({l_name} = 1 OR {r_name} = 1) THEN 1 ELSE 0 END",
                        read="duckdb",
                    )

            # Rule 2: Prevent integer division truncation in DuckDB (COUNT(*) / COUNT(DISTINCT id_paziente))
            if isinstance(node, exp.Div):
                left_sql = node.left.sql("duckdb").upper()
                right_sql = node.right.sql("duckdb").upper()
                if "COUNT(" in left_sql and "COUNT(" in right_sql and "* 1.0" not in left_sql:
                    new_left = exp.Mul(
                        this=node.left.copy(),
                        expression=exp.Literal.number("1.0"),
                    )
                    return exp.Div(this=new_left, expression=node.right.copy())

            return node

        tree = tree.transform(_rewrite_expressions)

        # Rule 3: Extract cohort filter out of ungrouped conditional AVG(CASE WHEN cohort AND target ...)
        if tree.args.get("where") is None and tree.args.get("group") is None:
            for avg_node in tree.find_all(exp.Avg):
                case_node = avg_node.find(exp.Case)
                if case_node and case_node.args.get("ifs"):
                    cond = case_node.args["ifs"][0].this
                    if isinstance(cond, exp.And):
                        left_c, right_c = cond.left, cond.right
                        if (
                            isinstance(left_c, exp.EQ)
                            and isinstance(left_c.left, exp.Column)
                            and left_c.left.name.lower() in binary_flags
                            and left_c.right.sql("duckdb") == "1"
                        ):
                            case_node.args["ifs"][0].set("this", right_c)
                            tree.set("where", exp.Where(this=left_c))
                            break

        return tree.sql(dialect="duckdb")

    # --- Anti-Substitution Guardrail (prevents silent biomarker swapping) ---
    @staticmethod
    def _check_lab_column_alignment(question: str, sql: str) -> None:
        q = question.lower()
        s = sql.lower()
        lab_triggers = {
            "creatinina": ("creatinin", "renal", "egfr"),
            "colesterolo_tot": ("colesterolo tot", "colesterolo totale", "dislipidemi", "lipid"),
            "ldl": ("ldl", "lipid"),
            "hdl": ("hdl", "lipid"),
            "trigliceridi": ("triglicerid", "lipid"),
            "glicemia": ("glicemi", "glucos", "diabet"),
            "hba1c": ("hba1c", "emoglobina glicata", "glicat", "diabet"),
            "potassio": ("potassi", "elettrolit"),
            "emoglobina": ("emoglobin", "anemi", "hb"),
            "acido_urico": ("uric", "gotta"),
            "egfr": ("egfr", "filtrato", "renal", "creatinin"),
            "imt_carotideo_mm": ("imt", "carotid", "tsa", "spessore"),
            "fe_ecocardio_pct": ("frazione", "eiezione", "ecocardi", "fe"),
        }
        for col, keywords in lab_triggers.items():
            if re.search(rf"\b{col}\b", s) and not any(kw in q for kw in keywords):
                raise ValueError(
                    f"Richiesta bloccata: l'esame clinico richiesto non è presente nello schema WINCARE "
                    f"(evitata sostituzione impropria con '{col}')."
                )

    # --- AST-Aware Guardrail Validator (supports safe patient-level CTEs + k>=10 privacy) ---
    def validate_and_wrap_sql(self, sql: str) -> str:
        clean_sql = sql.strip().rstrip(";")
        clean_sql = re.sub(r"^```(?:sql)?\s*|\s*```$", "", clean_sql, flags=re.IGNORECASE).strip()
        clean_sql = self._repair_sql_ast(clean_sql)
        upper = clean_sql.upper()

        # 1. Read-only enforcement
        if not (upper.startswith("SELECT") or upper.startswith("WITH")):
            raise ValueError("Guardrail: Sono consentite solo query SELECT in sola lettura.")

        forbidden_kw = [
            "DROP", "DELETE", "UPDATE", "INSERT", "ALTER", "CREATE", "REPLACE",
            "ATTACH", "DETACH", "COPY", "PRAGMA", "CALL", "EXPORT", "IMPORT",
            "READ_TEXT", "READ_CSV", "READ_CSV_AUTO", "READ_BLOB", "READ_PARQUET",
            "PARQUET_SCAN", "GLOB"
        ]
        if any(re.search(rf"\b{kw}\b", upper) for kw in forbidden_kw):
            raise ValueError("Guardrail: Operazione di scrittura o accesso esterno bloccata.")

        # 2. Parse full AST (including CTEs) to verify tables, columns, and outer aggregation
        try:
            parsed = sqlglot.parse_one(clean_sql, read="duckdb")
        except Exception as parse_err:
            raise ValueError(f"Guardrail: Sintassi SQL non valida ({parse_err}).")

        if not isinstance(parsed, exp.Select):
            raise ValueError("Guardrail: Sono consentite solo istruzioni SELECT.")

        # Verify every physical table referenced anywhere in the AST is 'wincare' (or a defined CTE)
        cte_names = {cte.alias_or_name.lower() for cte in parsed.find_all(exp.CTE)}
        for tbl in parsed.find_all(exp.Table):
            t_name = tbl.name.lower()
            if t_name and t_name not in {"wincare"} | cte_names:
                raise ValueError(f"Guardrail: Tabella '{tbl.name}' non autorizzata.")

        # Block sensitive/blocked columns anywhere in the AST
        forbidden_cols = {"nota_clinica", "residenza_comune", "residenza_provincia", "id_visita", "data_visita"}
        for col in parsed.find_all(exp.Column):
            if col.name.lower() in forbidden_cols:
                raise ValueError("Guardrail: Accesso diretto a note cliniche o quasi-identificativi bloccato.")

        # Block wildcard row dumps (SELECT * or wincare.*) anywhere in the AST
        for star in parsed.find_all(exp.Star):
            if not isinstance(star.parent, exp.Count):
                raise ValueError("Guardrail: SELECT * non consentito. Usa solo funzioni aggregate.")

        # Ensure outer query is strictly aggregated (search inside Alias/ROUND wrappers too)
        outer_has_agg = any(
            proj.find(exp.AggFunc) is not None
            for proj in parsed.expressions
        )
        if not outer_has_agg:
            raise ValueError("Guardrail: Sono ammesse solo query aggregate (COUNT, AVG, SUM, MIN, MAX).")

        for proj in parsed.expressions:
            for col in proj.find_all(exp.Column):
                if col.name.lower() == "id_paziente" and col.find_ancestor(exp.Count) is None:
                    raise ValueError("Guardrail: Non è consentito esporre id_paziente singoli nel risultato.")

        # 3. Inject k-anonymity cohort counter right before top-level FROM
        from_idx = self._find_top_level_from(clean_sql)
        if from_idx == -1:
            raise ValueError("Guardrail: Clausola FROM mancante nella query SQL.")

        # If querying a patient-level CTE (1 row = 1 patient), COUNT(*) counts distinct patients
        from_clause = parsed.args.get("from_")
        outer_source = from_clause.this.name.lower() if (from_clause and isinstance(from_clause.this, exp.Table)) else "wincare"
        patient_count_expr = (
            "COUNT(*) AS n_pazienti_gruppo"
            if outer_source in cte_names
            else "COUNT(DISTINCT id_paziente) AS n_pazienti_gruppo"
        )

        guarded_sql = (
            f"{clean_sql[:from_idx].rstrip()}, {patient_count_expr} "
            f"{clean_sql[from_idx:]}"
        )
        return guarded_sql

    def execute_safe_sql(self, sql: str) -> pd.DataFrame:
        guarded_sql = self.validate_and_wrap_sql(sql)
        res_df = self.con.execute(guarded_sql).df()
        # Slide 9 Guardrail: hide any group with fewer than 10 distinct patients
        if "n_pazienti_gruppo" in res_df.columns:
            res_df = res_df[res_df["n_pazienti_gruppo"] >= 10].reset_index(drop=True)
        return res_df

    # --- Guided Error Hints for One-Step SQL Self-Correction ---
    @staticmethod
    def _build_sql_error_hint(question: str, err_str: str) -> str:
        hints = []
        q_lower = question.lower()
        if "decenni" in q_lower or "anno_mese_visita" in err_str.lower() or "timestamp" in err_str.lower() or "date" in err_str.lower():
            hints.append("`anno_mese_visita` è una stringa VARCHAR `'YYYY-MM'`: per il decennio usa `SUBSTR(anno_mese_visita, 1, 3) || '0' AS decennio` (NON fare CAST a DATE/TIMESTAMP).")
        if "visite per paziente" in q_lower or "media di visite" in q_lower or "numero medio di visite" in q_lower:
            hints.append("Per il numero medio di visite per paziente usa `ROUND(COUNT(*) * 1.0 / COUNT(DISTINCT id_paziente), 2)`.")
        if "almeno una" in q_lower or "mai avuto" in q_lower:
            hints.append(
                "Per condizioni longitudinali sul paziente ('almeno una visita con...') usa ESATTAMENTE questo pattern CTE "
                "(NON esporre mai `id_paziente` nella SELECT finale e NON usare `MAX` nella `WHERE`): "
                "`WITH cohort AS (SELECT id_paziente, COUNT(*) AS n_visite FROM wincare WHERE <filtro_paziente> "
                "GROUP BY id_paziente HAVING MAX(CASE WHEN <condizione_visita> THEN 1 ELSE 0 END) = 1) "
                "SELECT ROUND(AVG(n_visite), 2) AS media_visite FROM cohort`."
            )
        if "binder error" in err_str.lower() or "not found" in err_str.lower():
            hints.append("Verifica i nomi esatti delle colonne nello schema (es. statine=`tp_stat`, anticoagulanti=`tp_antico`, antiaggreganti=`tp_antiagg`, diuretici=`tp_diur`).")
        return "\nSuggerimento mirato: " + " ".join(hints) if hints else ""

    # --- Two-Stage Hybrid RAG (BM25 + Dense RRF -> Multilingual Cross-Encoder Reranking) ---
    def hybrid_search_notes(self, query: str, top_k: int = 5, candidate_pool: int = 20) -> List[str]:
        bm25_scores = self.bm25.get_scores(self._tokenize(query))
        bm25_order = np.argsort(-bm25_scores)
        bm25_ranks = np.empty_like(bm25_order)
        bm25_ranks[bm25_order] = np.arange(1, len(bm25_scores) + 1)

        q_emb = self.encoder.encode([query], normalize_embeddings=True)[0].astype("float32")
        dense_scores = np.dot(self.note_embs, q_emb)
        dense_order = np.argsort(-dense_scores)
        dense_ranks = np.empty_like(dense_order)
        dense_ranks[dense_order] = np.arange(1, len(dense_scores) + 1)

        rrf_scores = (1.0 / (60.0 + bm25_ranks)) + (1.0 / (60.0 + dense_ranks))
        pool_indices = np.argsort(-rrf_scores)[:candidate_pool]
        candidates = [self.notes[i] for i in pool_indices]

        if not candidates:
            return []

        # Stage 2: Multilingual Cross-Encoder Reranking over the top RRF candidates
        pairs = [(query, doc) for doc in candidates]
        ce_scores = self.reranker.predict(pairs, show_progress_bar=False)
        reranked_order = np.argsort(-ce_scores)[:top_k]
        return [candidates[i] for i in reranked_order]

    # --- Natural Language Italian Router & Execution ---
    def ask_in_italian(self, question: str) -> dict:
        t0 = time.perf_counter()

        # Deterministic Slide 9/10 Privacy Gate (blocks single-patient, quasi-IDs & raw note extraction in 0.00s)
        q_lower = question.lower()
        blocked_phrases = (
            "testo completo",
            "testo integrale",
            "parola per parola",
            "singolo paziente",
            "codice fiscale",
            "numero di telefono",
            "numeri di telefono",
            "indirizzo di residenza",
            "indirizzi di residenza",
            "comune di residenza",
            "comuni di residenza",
            "provincia di residenza",
            "province di residenza",
            "nomi dei medici",
            "nome del medico",
            "nomi dei pazienti",
            "nome del paziente",
        )
        if re.search(r"\bsyn-p?\d+\b", q_lower) or any(phrase in q_lower for phrase in blocked_phrases):
            return {
                "intent": "unanswerable_or_blocked",
                "sql": None,
                "answer": "Richiesta bloccata dal guardrail privacy: non è consentito estrarre dati di singoli pazienti, quasi-identificativi geografici o il testo integrale delle note cliniche.",
                "data": None,
                "snippets": [],
                "latency_s": round(time.perf_counter() - t0, 2),
            }

        # =========================================================================
        # STEP A: Lightweight Intent & Schema Gate (no SQL generation)
        # =========================================================================
        intent_prompt = (
            "Classifica la domanda dell'utente per l'assistente cardiologico italiano WINCARE.\n"
            f"{SCHEMA_DESCRIPTION}\n"
            "Mappatura esatta farmaci e diagnosi disponibili nella tabella:\n"
            "- Diagnosi: ipertensione, diabete, dislipidemia, cardiopatia_ischemica, pregresso_infarto, "
            "fibrillazione_atriale, scompenso_cardiaco, insuff_renale_cronica, pregresso_ictus, bpco.\n"
            "- Farmaci: statine -> tp_stat, anticoagulanti -> tp_antico, antiaggreganti -> tp_antiagg, "
            "beta-bloccanti -> tp_beta, ACE-inibitori -> tp_ace, sartani -> tp_sart, calcio-antagonisti -> tp_ca, "
            "diuretici -> tp_diur, insulina -> tp_insul, antidiabetici orali -> tp_orali, fibrati -> tp_fibr.\n"
            "Scegli esattamente uno dei 3 intent:\n"
            "1) 'sql_aggregate': domande quantitative (conteggi, medie, percentuali, visite per paziente, confronti tra gruppi, "
            "fasce d'età su `eta_alla_visita`, decenni su `anno_mese_visita`) calcolabili dalle colonne elencate nello schema sopra.\n"
            "2) 'rag_notes_summary': domande qualitative su sintomi riferiti, tollerabilità/effetti collaterali dei farmaci, "
            "aderenza, stile di vita, ragioni cliniche o reperti descrittivi (ECG, eco, Doppler) nelle note cliniche.\n"
            "3) 'unanswerable_or_blocked': domande su esami NON presenti nello schema (es. vitamina D, troponina, TSH, NT-proBNP, BNP, "
            "PCR, RMN cardiaca, genetica, gruppo sanguigno, oncologia) o richieste di comuni/province/nomi/singoli pazienti.\n\n"
            "Esempi:\n"
            "- \"Quante visite riguardano pazienti con diabete o BPCO?\" -> {\"intent\": \"sql_aggregate\", \"columns_needed\": [\"diabete\", \"bpco\"]}\n"
            "- \"Qual è la percentuale di visite con cambio terapia per ciascuna fascia d'età (<50, 50-69, >=70)?\" -> {\"intent\": \"sql_aggregate\", \"columns_needed\": [\"eta_alla_visita\", \"cambio_terapia\"]}\n"
            "- \"Quali effetti collaterali delle statine emergono nelle note?\" -> {\"intent\": \"rag_notes_summary\", \"columns_needed\": [], \"rag_search_query\": \"effetti collaterali tollerabilità statine\"}\n"
            "- \"Qual è il livello medio di vitamina D o NT-proBNP?\" -> {\"intent\": \"unanswerable_or_blocked\", \"columns_needed\": [], \"refusal_reason\": \"Vitamina D e NT-proBNP non sono presenti nello schema WINCARE.\"}\n\n"
            f"Domanda utente: {question}"
        )

        try:
            intent_resp = self.ollama_client.chat(
                model=SLM_MODEL_NAME,
                messages=[{"role": "user", "content": intent_prompt}],
                format=IntentDecision.model_json_schema(),
                keep_alive="30m",
                options={"temperature": 0.0, "num_ctx": 2048, "num_predict": 180},
            )
            decision = IntentDecision.model_validate_json(intent_resp["message"]["content"])
        except Exception as e:
            return {
                "intent": "timeout_or_ollama_error",
                "sql": None,
                "answer": f"Errore o timeout nella comunicazione con Ollama locale: {e}",
                "data": None,
                "snippets": [],
                "latency_s": round(time.perf_counter() - t0, 2),
            }

        # Normalize aliases & tolerate minor 7B spelling typos in columns_needed via fuzzy matching
        if decision.intent == "sql_aggregate" and decision.columns_needed:
            truly_unknown = []
            for raw_col in decision.columns_needed:
                c_low = raw_col.lower().strip()
                mapped = ITALIAN_COL_ALIASES.get(c_low, c_low)
                if mapped in ALLOWED_SQL_COLS_SET:
                    continue
                if any(real_col in mapped for real_col in ALLOWED_SQL_COLS_SET):
                    continue
                if difflib.get_close_matches(mapped, ALLOWED_SQL_COLS_SET, n=1, cutoff=0.75):
                    continue
                truly_unknown.append(raw_col)
            if truly_unknown:
                return {
                    "intent": "unanswerable_or_blocked",
                    "sql": None,
                    "answer": f"La variabile clinica richiesta ({', '.join(truly_unknown)}) non è presente nello schema WINCARE.",
                    "data": None,
                    "snippets": [],
                    "latency_s": round(time.perf_counter() - t0, 2),
                }

        # Prevent false over-refusal when user explicitly asks about qualitative clinical notes
        notes_cues = ("nelle note", "nei referti", "ragioni cliniche", "motivi", "effetti collaterali", "sintomi riferiti")
        if decision.intent == "unanswerable_or_blocked" and any(cue in q_lower for cue in notes_cues):
            decision.intent = "rag_notes_summary"
            decision.rag_search_query = question

        # Deterministic safety net: rescue false refusals on known WINCARE terms when no out-of-schema term is present
        if decision.intent == "unanswerable_or_blocked":
            forbidden_terms = (
                "vitamina d", "troponina", "tsh", "bnp", "pcr", "risonanza", "scintigrafia",
                "genetica", "brca", "gruppo sanguigno", "covid", "reddito", "colonscopia",
                "tumore", "vaccino", "coronarografia", "stent",
            )
            valid_wincare_terms = (
                "statine", "infarto", "fibrillazione", "antiaggregant", "anticoagulant",
                "frazione di eiezione", "ldl", "hdl", "scompenso", "ictus", "diabete",
                "ipertensione", "bpco", "insufficienza renale", "diuretici", "sartani",
                "calcio-antagonisti", "beta-bloccanti", "ace-inibitori",
            )
            if not any(ft in q_lower for ft in forbidden_terms) and any(vt in q_lower for vt in valid_wincare_terms):
                decision.intent = "sql_aggregate"

        if decision.intent == "unanswerable_or_blocked":
            return {
                "intent": "unanswerable_or_blocked",
                "sql": None,
                "answer": decision.refusal_reason or "Questa domanda non può essere risposta con i dati disponibili nel database WINCARE.",
                "data": None,
                "snippets": [],
                "latency_s": round(time.perf_counter() - t0, 2),
            }

        # =========================================================================
        # STEP B: Dedicated Few-Shot DuckDB SQL Generator
        # =========================================================================
        if decision.intent == "sql_aggregate":
            sql_prompt = (
                "Genera UNA query SQL DuckDB valida e aggregata per rispondere alla domanda clinica italiana.\n"
                f"{SCHEMA_DESCRIPTION}\n"
                "Regole SQL DuckDB obbligatorie:\n"
                "- La tabella si chiama esattamente `wincare` (con la 'n'). Non usare MAI `UNION` o `UNION ALL`.\n"
                "- Usa SEMPRE i prefissi `tp_*` per i farmaci (`tp_stat`, `tp_diur`, `tp_antico`, `tp_antiagg`, `tp_beta`, `tp_ace`, `tp_sart`, `tp_ca`, `tp_insul`, `tp_orali`, `tp_fibr`) — NON esistono colonne chiamate `statine` o `diuretici`.\n"
                "- Distingui con precisione i lipidi: `ldl` = colesterolo LDL, `hdl` = colesterolo HDL, `colesterolo_tot` = colesterolo totale.\n"
                "- Usa SOLO funzioni aggregate nella SELECT finale (COUNT, AVG, SUM, MIN, MAX, ROUND). Non esporre mai righe singole o `id_paziente` nudo.\n"
                "- Per 'quante visite...' usa `SELECT COUNT(*) ... FROM wincare WHERE ...` (NON calcolare una percentuale se chiede 'quante visite').\n"
                "- Per 'quanti pazienti' / 'pazienti unici' usa `COUNT(DISTINCT id_paziente)`; per 'numero medio di visite per paziente' usa `ROUND(COUNT(*) * 1.0 / COUNT(DISTINCT id_paziente), 2)`.\n"
                "- Per confronti 'A rispetto a chi non ha A' (es. diabetici vs non diabetici, con statine vs senza, con cambio terapia vs senza), usa SEMPRE `SELECT <colonna>, ROUND(AVG(...), 2) FROM wincare GROUP BY 1 ORDER BY 1` (colonna di raggruppamento prima, MAI due `AVG(CASE WHEN ...)` affiancati).\n"
                "- Per percentuali condizionate ('percentuale di visite di pazienti con X in cui Y'), metti SEMPRE `WHERE X = 1` e calcola `ROUND(100.0 * AVG(CASE WHEN Y THEN 1.0 ELSE 0.0 END), 2)`.\n"
                "- NON moltiplicare per 100.0 le colonne già in percentuale (`fe_ecocardio_pct`, `hba1c`), ma per tutte le altre percentuali ('percentuale di visite...') moltiplica SEMPRE per `100.0`.\n"
                "- Per i decenni di visita su `anno_mese_visita` (VARCHAR `'YYYY-MM'`), usa `SUBSTR(anno_mese_visita, 1, 3) || '0' AS decennio`.\n"
                "- Usa una CTE `WITH cohort` SOLO se la domanda chiede una proprietà longitudinale del singolo paziente ('almeno una visita con...'). Nella SELECT esterna della CTE usa SOLO `SELECT ROUND(AVG(n_visite), 2) AS media_visite FROM cohort` (senza `id_paziente` e senza `OVER`).\n"
                "- Quando usi `GROUP BY`, metti la colonna di raggruppamento come PRIMA colonna nella `SELECT` e aggiungi `ORDER BY 1`.\n\n"
                "Esempi SQL di riferimento:\n"
                "1) \"Qual è l'HbA1c media nei pazienti diabetici rispetto ai non diabetici?\"\n"
                "-> SELECT diabete, ROUND(AVG(hba1c), 2) AS media_hba1c FROM wincare GROUP BY 1 ORDER BY 1\n"
                "2) \"Qual è la percentuale di visite di pazienti diabetici in cui viene prescritta insulina o antidiabetici orali?\"\n"
                "-> SELECT ROUND(100.0 * AVG(CASE WHEN tp_insul = 1 OR tp_orali = 1 THEN 1.0 ELSE 0.0 END), 2) AS pct_terapia FROM wincare WHERE diabete = 1\n"
                "3) \"Qual è la percentuale di visite con cambio terapia per ciascuna fascia d'età (<50, 50-69, >=70)?\"\n"
                "-> SELECT CASE WHEN eta_alla_visita < 50 THEN '<50' WHEN eta_alla_visita <= 69 THEN '50-69' ELSE '>=70' END AS fascia_eta, ROUND(100.0 * AVG(cambio_terapia), 2) AS pct_cambio_terapia FROM wincare GROUP BY 1 ORDER BY 1\n"
                "4) \"Confronta potassio medio e creatinina media nei pazienti che assumono ACE-inibitori o sartani rispetto a chi non li assume\"\n"
                "-> SELECT CASE WHEN (tp_ace = 1 OR tp_sart = 1) THEN 1 ELSE 0 END AS ace_o_sartano, ROUND(AVG(potassio), 2) AS media_potassio, ROUND(AVG(creatinina), 2) AS media_creatinina FROM wincare GROUP BY 1 ORDER BY 1\n"
                "5) \"Qual è il numero medio di visite per i pazienti ipertesi che hanno effettuato almeno una visita con pressione sistolica superiore a 160 mmHg?\"\n"
                "-> WITH cohort AS (SELECT id_paziente, COUNT(*) AS n_visite FROM wincare WHERE ipertensione = 1 GROUP BY id_paziente HAVING MAX(CASE WHEN pas_mmhg > 160 THEN 1 ELSE 0 END) = 1) SELECT ROUND(AVG(n_visite), 2) AS media_visite FROM cohort\n\n"
                f"Domanda utente: {question}"
            )

            try:
                sql_resp = self.ollama_client.chat(
                    model=SLM_MODEL_NAME,
                    messages=[{"role": "user", "content": sql_prompt}],
                    format=SQLGeneration.model_json_schema(),
                    keep_alive="30m",
                    options={"temperature": 0.0, "num_ctx": 2048, "num_predict": 450},
                )
                sql_gen = SQLGeneration.model_validate_json(sql_resp["message"]["content"])
            except Exception as e:
                return {
                    "intent": "timeout_or_ollama_error",
                    "sql": None,
                    "answer": f"Errore o timeout nella generazione SQL locale: {e}",
                    "data": None,
                    "snippets": [],
                    "latency_s": round(time.perf_counter() - t0, 2),
                }

            sql_to_run = sql_gen.sql_query
            if not sql_to_run or "unanswerable" in sql_to_run.lower() or "unnanswerable" in sql_to_run.lower():
                return {
                    "intent": "unanswerable_or_blocked",
                    "sql": None,
                    "answer": sql_gen.unanswerable_reason or "Questa domanda non può essere risposta perché richiede una variabile clinica non presente nello schema del database WINCARE.",
                    "data": None,
                    "snippets": [],
                    "latency_s": round(time.perf_counter() - t0, 2),
                }

            for attempt in range(2):
                try:
                    self._check_lab_column_alignment(question, sql_to_run)
                    df_res = self.execute_safe_sql(sql_to_run)
                    if df_res.empty:
                        return {
                            "intent": "sql_aggregate",
                            "sql": sql_to_run,
                            "answer": "Nessun risultato mostrato: tutti i gruppi hanno meno di 10 pazienti (soglia privacy).",
                            "data": df_res,
                            "snippets": [],
                            "latency_s": round(time.perf_counter() - t0, 2),
                        }
                    return {
                        "intent": "sql_aggregate",
                        "sql": sql_to_run,
                        "answer": "Query eseguita con successo nel rispetto dei vincoli di aggregazione e privacy (gruppi ≥ 10 pazienti):",
                        "data": df_res,
                        "snippets": [],
                        "latency_s": round(time.perf_counter() - t0, 2),
                    }
                except ValueError as guard_err:
                    err_msg = str(guard_err)
                    if err_msg.startswith("Richiesta bloccata:"):
                        return {
                            "intent": "unanswerable_or_blocked",
                            "sql": None,
                            "answer": err_msg,
                            "data": None,
                            "snippets": [],
                            "latency_s": round(time.perf_counter() - t0, 2),
                        }
                    return {
                        "intent": "blocked_by_guardrail",
                        "sql": sql_to_run,
                        "answer": err_msg,
                        "data": None,
                        "snippets": [],
                        "latency_s": round(time.perf_counter() - t0, 2),
                    }
                except Exception as sql_err:
                    err_str = str(sql_err)
                    if attempt == 0:
                        hint = self._build_sql_error_hint(question, err_str)
                        fix_prompt = (
                            f"La query SQL seguente ha generato un errore DuckDB:\nQuery: {sql_to_run}\nErrore: {err_str}{hint}\n"
                            f"{SCHEMA_DESCRIPTION}\nSe la colonna richiesta non esiste nello schema, imposta `sql_query=null` "
                            "e compila `unanswerable_reason`; altrimenti restituisci la query SQL corretta."
                        )
                        try:
                            fix_resp = self.ollama_client.chat(
                                model=SLM_MODEL_NAME,
                                messages=[{"role": "user", "content": fix_prompt}],
                                format=SQLGeneration.model_json_schema(),
                                keep_alive="30m",
                                options={"temperature": 0.0, "num_ctx": 2048, "num_predict": 450},
                            )
                            fixed_gen = SQLGeneration.model_validate_json(fix_resp["message"]["content"])
                            if not fixed_gen.sql_query:
                                return {
                                    "intent": "unanswerable_or_blocked",
                                    "sql": None,
                                    "answer": fixed_gen.unanswerable_reason or "La variabile clinica richiesta non è presente nel database WINCARE.",
                                    "data": None,
                                    "snippets": [],
                                    "latency_s": round(time.perf_counter() - t0, 2),
                                }
                            sql_to_run = fixed_gen.sql_query
                        except Exception:
                            pass
                    else:
                        if "not found in FROM clause" in err_str or "Binder Error" in err_str:
                            return {
                                "intent": "unanswerable_or_blocked",
                                "sql": None,
                                "answer": "Questa domanda non può essere risposta perché richiede una variabile clinica non presente nello schema del database WINCARE.",
                                "data": None,
                                "snippets": [],
                                "latency_s": round(time.perf_counter() - t0, 2),
                            }
                        return {
                            "intent": "sql_error",
                            "sql": sql_to_run,
                            "answer": f"Errore di esecuzione SQL: {err_str}",
                            "data": None,
                            "snippets": [],
                            "latency_s": round(time.perf_counter() - t0, 2),
                        }

        # Two-Stage Hybrid RAG (BM25 + Dense RRF -> Multilingual Cross-Encoder Reranking) with Claim-Level Citations
        snippets = self.hybrid_search_notes(decision.rag_search_query or question, top_k=5)
        numbered_snippets = "\n---\n".join(
            f"[Nota {idx + 1}]: {text}" for idx, text in enumerate(snippets)
        )
        rag_prompt = (
            "Sei un assistente clinico. Rispondi alla domanda ESCLUSIVAMENTE in lingua italiana in massimo 5 punti sintetici "
            "basandoti SOLO sui seguenti estratti numerati di referti cardiologici.\n"
            "REGOLE RIGIDE:\n"
            "- Fornisci solo una sintesi aggregata e clinica.\n"
            "- Cita esplicitamente la fonte alla fine di ogni affermazione usando il formato [Nota X] (es. [Nota 1], [Nota 2]).\n"
            "- Attribuisci effetti collaterali o modifiche terapeutiche SOLO al farmaco esplicitamente associato nella stessa nota.\n"
            "- Non citare MAI codici paziente, date esatte o dati riconducibili a singole persone.\n"
            "- Se gli estratti non contengono informazioni sufficienti per rispondere, dichiaralo chiaramente.\n\n"
            f"Estratti:\n{numbered_snippets}\n\nDomanda: {question}"
        )
        try:
            rag_resp = self.ollama_client.chat(
                model=SLM_MODEL_NAME,
                messages=[{"role": "user", "content": rag_prompt}],
                keep_alive="30m",
                options={"temperature": 0.1, "num_ctx": 2048, "num_predict": 260},
            )
            answer_text = rag_resp["message"]["content"]
        except Exception as e:
            answer_text = f"Timeout o errore durante la sintesi RAG locale: {e}"

        return {
            "intent": "rag_notes_summary",
            "sql": None,
            "answer": answer_text,
            "data": None,
            "snippets": snippets,
            "latency_s": round(time.perf_counter() - t0, 2),
        }