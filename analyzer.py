import re
from pathlib import Path
from datetime import datetime
import pymupdf as fitz
from docx import Document
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER

CLAUSE_PATTERNS = {
    "Confidentiality": [r"\bconfidential(?:ity)?\b", r"\bnon[- ]disclosure\b", r"\bproprietary information\b"],
    "Termination": [r"\bterminat(?:e|ion|ed)\b", r"\bnotice period\b", r"\bexpire|expiration\b"],
    "Payment Terms": [r"\bpayment\b", r"\binvoice\b", r"\bfees?\b", r"\bwithin\s+\d+\s+days\b"],
    "Liability": [r"\bliabilit(?:y|ies)\b", r"\bdamages\b", r"\blimitation of liability\b"],
    "Indemnification": [r"\bindemnif(?:y|ication)\b", r"\bhold harmless\b"],
    "Intellectual Property": [r"\bintellectual property\b", r"\bownership\b", r"\bcopyright\b", r"\bwork product\b"],
    "Data Protection": [r"\bpersonal data\b", r"\bdata protection\b", r"\bGDPR\b", r"\bHIPAA\b", r"\bprivacy\b"],
    "Governing Law": [r"\bgoverning law\b", r"\bgoverned by the laws\b", r"\bjurisdiction\b"],
    "Dispute Resolution": [r"\barbitration\b", r"\bdispute resolution\b", r"\bmediation\b", r"\bcourt of\b"],
    "Renewal": [r"\bauto(?:matic)? renewal\b", r"\brenew(?:al|s|ed)?\b"],
    "Force Majeure": [r"\bforce majeure\b", r"\bevents beyond (?:the )?control\b"],
    "Warranties": [r"\bwarrant(?:y|ies)\b", r"\bas is\b", r"\bdisclaim(?:er|s|ed)?\b"],
    "Non-Compete / Non-Solicit": [r"\bnon[- ]compete\b", r"\bnon[- ]solicit\b", r"\bsolicit(?:ation)?\b"],
    "Assignment": [r"\bassign(?:ment|ed)?\b", r"\btransfer of this agreement\b"],
    "Audit Rights": [r"\baudit rights?\b", r"\binspect(?:ion)? rights?\b"],
    "Service Levels": [r"\bservice level agreement\b", r"\bSLA\b", r"\buptime\b", r"\bavailability\b"],
}

RISK_RULES = [
    ("Unlimited liability", r"\bunlimited liability\b|\bwithout limitation(?: on)? liability\b", 30,
     "The wording may create uncapped liability. Confirm whether a liability cap or exceptions are intended."),
    ("Broad indemnity", r"\bindemnif(?:y|ies|ication)\b.{0,180}\bany and all\b|\bany and all claims\b", 20,
     "The indemnity language may be broad. Review scope, exclusions, procedures, and liability caps."),
    ("Automatic renewal", r"\bautomatically renew\b|\bautomatic renewal\b", 12,
     "Automatic renewal can create an unwanted extension if notice deadlines are missed."),
    ("Short termination notice", r"\b\d{1,2}\s+days?\s+(?:written\s+)?notice\b", 8,
     "A short notice period may be operationally difficult. Check whether it fits the parties' needs."),
    ("Unilateral amendment", r"\b(?:sole discretion|unilaterally)\b.{0,100}\b(?:amend|modify|change)\b|\bmay amend this agreement at any time\b", 18,
     "One party may have broad power to change terms. Review notice and consent protections."),
    ("Missing confidentiality wording", None, 8,
     "No clear confidentiality phrase was detected by this basic rule-based scan. Confirm whether one is required."),
    ("No termination wording detected", None, 8,
     "No clear termination phrase was detected by this basic rule-based scan. Check whether termination rights are addressed."),
]


def extract_text_from_file(path):
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        with fitz.open(path) as pdf:
            return "\n".join(page.get_text("text") for page in pdf)
    if suffix == ".docx":
        doc = Document(path)
        return "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    if suffix == ".txt":
        return path.read_text(encoding="utf-8", errors="replace")
    raise ValueError("Unsupported file type.")


def split_sentences(text):
    text = re.sub(r"[ \t]+", " ", text)
    chunks = re.split(r"(?<=[.!?;])\s+|\n+", text)
    return [c.strip() for c in chunks if len(c.strip()) > 15]


def extract_clauses(text):
    sentences = split_sentences(text)
    clauses = []
    seen = set()
    for label, patterns in CLAUSE_PATTERNS.items():
        matches = []
        for sentence in sentences:
            if any(re.search(p, sentence, re.IGNORECASE) for p in patterns):
                normalized = re.sub(r"\s+", " ", sentence).strip()
                if normalized not in seen:
                    matches.append(normalized)
                    seen.add(normalized)
        if matches:
            clauses.append({"type": label, "count": len(matches), "snippets": matches[:8]})
    return clauses


def extract_dates(text):
    patterns = [
        r"\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4})\b",
        r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2},?\s+\d{4}\b",
        r"\b\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}\b",
    ]
    found = []
    for pattern in patterns:
        for match in re.finditer(pattern, text, re.IGNORECASE):
            item = match.group(0)
            if item not in found:
                found.append(item)
    return found[:50]


def extract_amounts(text):
    pattern = r"(?:[$₹€£]\s?\d[\d,]*(?:\.\d{1,2})?|\b\d[\d,]*(?:\.\d{1,2})?\s?(?:USD|INR|EUR|GBP|dollars?|rupees?)\b)"
    return list(dict.fromkeys(m.group(0) for m in re.finditer(pattern, text, re.IGNORECASE)))[:50]


def extract_obligations(text):
    triggers = re.compile(
        r"\b(shall|must|required to|agrees to|undertakes to|is responsible for|will pay|will provide)\b",
        re.IGNORECASE,
    )
    obligations = []
    for sentence in split_sentences(text):
        if triggers.search(sentence):
            obligations.append(sentence)
    return obligations[:30]


def assess_risks(text, clauses):
    risks = []
    for title, pattern, points, explanation in RISK_RULES:
        if pattern is not None:
            matches = list(re.finditer(pattern, text, re.IGNORECASE))
            for match in matches[:3]:
                start = max(0, text.rfind(".", 0, match.start()) + 1)
                end_candidates = [p for p in [text.find(".", match.end()), text.find("\n", match.end())] if p != -1]
                end = min(end_candidates) + 1 if end_candidates else min(len(text), match.end() + 240)
                snippet = re.sub(r"\s+", " ", text[start:end]).strip()
                risks.append({"title": title, "severity": "High" if points >= 25 else "Medium" if points >= 12 else "Review",
                              "points": points, "reason": explanation, "evidence": snippet[:500]})
    clause_types = {c["type"] for c in clauses}
    if "Confidentiality" not in clause_types:
        risks.append({"title": "Confidentiality clause not detected", "severity": "Review", "points": 8,
                      "reason": RISK_RULES[5][3], "evidence": "No matching confidentiality clause was identified."})
    if "Termination" not in clause_types:
        risks.append({"title": "Termination clause not detected", "severity": "Review", "points": 8,
                      "reason": RISK_RULES[6][3], "evidence": "No matching termination clause was identified."})
    return risks[:25]


def analyze_contract(text, contract_type="General Agreement"):
    clauses = extract_clauses(text)
    risks = assess_risks(text, clauses)
    # A transparent heuristic score, not a legal probability or legal conclusion.
    raw_score = sum(r["points"] for r in risks)
    score = min(100, raw_score)
    level = "High" if score >= 40 else "Medium" if score >= 18 else "Low"
    parties = []
    for pattern in [r"\bbetween\s+([^,\n]{2,100})\s+and\s+([^,\n]{2,100})", r"\bby and between\s+([^,\n]{2,100})\s+and\s+([^,\n]{2,100})"]:
        m = re.search(pattern, text, re.IGNORECASE)
        if m:
            parties.extend([m.group(1).strip(), m.group(2).strip()])
            break
    return {
        "contract_type": contract_type,
        "word_count": len(re.findall(r"\b\w+\b", text)),
        "clause_count": sum(c["count"] for c in clauses),
        "clauses": clauses,
        "risks": risks,
        "risk_score": score,
        "risk_level": level,
        "dates": extract_dates(text),
        "amounts": extract_amounts(text),
        "obligations": extract_obligations(text),
        "parties": parties,
        "governing_law_found": any(c["type"] == "Governing Law" for c in clauses),
        "disclaimer": "Automated screening only. Flags and scores are heuristic, may miss important issues, and are not legal advice."
    }


def compare_contracts(text_a, text_b, name_a="Contract A", name_b="Contract B"):
    sentences_a = split_sentences(text_a)
    sentences_b = split_sentences(text_b)
    combined = sentences_a + sentences_b
    if not sentences_a or not sentences_b:
        return {"name_a": name_a, "name_b": name_b, "similarity": 0, "pairs": [], "unique_a": sentences_a[:10], "unique_b": sentences_b[:10]}
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=12000)
    matrix = vectorizer.fit_transform(combined)
    a_mat = matrix[:len(sentences_a)]
    b_mat = matrix[len(sentences_a):]
    sim = cosine_similarity(a_mat, b_mat)
    pairs = []
    used_b = set()
    for i, sentence in enumerate(sentences_a):
        j = int(sim[i].argmax())
        score = float(sim[i, j])
        if score >= 0.15 and j not in used_b:
            used_b.add(j)
            pairs.append({"a": sentence, "b": sentences_b[j], "similarity": round(score * 100, 1),
                          "match": "Very similar" if score >= .75 else "Similar" if score >= .4 else "Possible match"})
    pairs.sort(key=lambda p: p["similarity"], reverse=True)
    unique_a = [s for i, s in enumerate(sentences_a) if max(sim[i]) < .15][:15]
    unique_b = [s for j, s in enumerate(sentences_b) if max(sim[:, j]) < .15][:15]
    overall = float(cosine_similarity(
        vectorizer.transform([" ".join(sentences_a)]),
        vectorizer.transform([" ".join(sentences_b)])
    )[0, 0]) * 100
    return {"name_a": name_a, "name_b": name_b, "similarity": round(overall, 1),
            "pairs": pairs[:30], "unique_a": unique_a, "unique_b": unique_b}


def answer_contract_question(text, question):
    # Retrieval-based answer: select the most similar sentences, then quote them.
    sentences = split_sentences(text)
    if not sentences:
        return {"answer": "No readable text was extracted from this contract.", "evidence": []}
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    try:
        matrix = vectorizer.fit_transform(sentences + [question])
        scores = cosine_similarity(matrix[-1], matrix[:-1]).flatten()
    except ValueError:
        return {"answer": "I could not match that question to the contract text. Try different keywords.", "evidence": []}
    indexes = scores.argsort()[::-1][:3]
    evidence = [{"text": sentences[i], "similarity": round(float(scores[i]) * 100, 1)} for i in indexes if scores[i] > 0]
    if not evidence:
        return {"answer": "I could not find a clearly related passage in the uploaded contract. Try asking with a clause keyword, such as termination, payment, or confidentiality.", "evidence": []}
    return {"answer": "These are the most relevant passages found in the contract. This is retrieval-based matching, not a generated legal interpretation.", "evidence": evidence}


def create_pdf_report(filename, contract_type, created_at, result, output_path):
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="ReportTitle", parent=styles["Title"], alignment=TA_CENTER, textColor=colors.HexColor("#183153")))
    styles.add(ParagraphStyle(name="SmallBody", parent=styles["BodyText"], fontSize=8, leading=10))
    story = [
        Paragraph("LegalLens AI — Contract Analysis Report", styles["ReportTitle"]),
        Spacer(1, 12),
        Paragraph(f"<b>File:</b> {filename}", styles["BodyText"]),
        Paragraph(f"<b>Contract type:</b> {contract_type}", styles["BodyText"]),
        Paragraph(f"<b>Analyzed:</b> {created_at}", styles["BodyText"]),
        Paragraph(f"<b>Heuristic risk score:</b> {result['risk_score']}/100 ({result['risk_level']})", styles["BodyText"]),
        Paragraph(f"<b>Word count:</b> {result['word_count']} | <b>Detected clause snippets:</b> {result['clause_count']}", styles["BodyText"]),
        Spacer(1, 10),
        Paragraph("Potential review flags", styles["Heading2"]),
    ]
    if result["risks"]:
        for risk in result["risks"]:
            story.append(Paragraph(f"<b>{risk['severity']}: {risk['title']}</b>", styles["BodyText"]))
            story.append(Paragraph(risk["reason"], styles["SmallBody"]))
            if risk.get("evidence"):
                story.append(Paragraph("Evidence: " + risk["evidence"][:450].replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"), styles["SmallBody"]))
            story.append(Spacer(1, 5))
    else:
        story.append(Paragraph("No flags were raised by the configured rules. This does not mean the contract is risk-free.", styles["BodyText"]))
    story.append(Spacer(1, 8))
    story.append(Paragraph("Detected clauses", styles["Heading2"]))
    for clause in result["clauses"]:
        story.append(Paragraph(f"<b>{clause['type']}</b> ({clause['count']} snippet(s))", styles["BodyText"]))
        for snippet in clause["snippets"][:3]:
            safe = snippet.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            story.append(Paragraph("• " + safe[:450], styles["SmallBody"]))
        story.append(Spacer(1, 4))
    story.append(Spacer(1, 10))
    story.append(Paragraph("<b>Important:</b> " + result["disclaimer"], styles["SmallBody"]))
    SimpleDocTemplate(str(output_path), pagesize=letter, rightMargin=40, leftMargin=40, topMargin=40, bottomMargin=40).build(story)
