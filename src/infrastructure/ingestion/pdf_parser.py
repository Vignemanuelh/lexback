"""Extraction texte (pypdf + repli OCR Gemini) et structuration automatique des lois PDF béninoises."""

from __future__ import annotations

import logging
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

from google.genai import types
from pypdf import PdfReader

from src.core.config import get_settings
from src.infrastructure.llm.gemini_client import GeminiClient
from src.infrastructure.llm.retry import run_gemini_with_fallback

logger = logging.getLogger(__name__)

FRENCH_MONTHS: dict[str, int] = {
    "janvier": 1,
    "fevrier": 2,
    "février": 2,
    "mars": 3,
    "avril": 4,
    "mai": 5,
    "juin": 6,
    "juillet": 7,
    "aout": 8,
    "août": 8,
    "septembre": 9,
    "octobre": 10,
    "novembre": 11,
    "decembre": 12,
    "décembre": 12,
}

# Repérage des niveaux hiérarchiques juridiques (Livre, Titre, Chapitre, Section)
STRUCTURE_REGEX = re.compile(
    r"^\s*(LIVRE|TITRE|CHAPITRE|SECTION)\s+"
    r"([IVXLCDM\d]+|PRELIMINAIRE|PRÉLIMINAIRE|PREMIER|PREMIERE|PREMIÈRE|"
    r"DEUXIEME|DEUXIÈME|TROISIEME|TROISIÈME|QUATRIEME|QUATRIÈME|"
    r"CINQUIEME|CINQUIÈME|SIXIEME|SIXIÈME|SEPTIEME|SEPTIÈME|HUITIEME|HUITIÈME)"
    r"(?:\s*[:–-]\s*(.*))?\s*$",
    re.MULTILINE | re.IGNORECASE,
)

# Repérage strict des débuts d'articles en début de ligne (RG-JUR3 : pas de coupe en milieu de phrase)
ARTICLE_HEADER_REGEX = re.compile(
    r"^\s*(?:Article|Art\.)\s*(1er|\d+(?:\s*(?:bis|ter|quater))?(?:[-–]\d+)?)\s*([:.\-–])\s*(.*)",
    re.MULTILINE | re.IGNORECASE,
)

# Ligne de sommaire typique (suite de points suivie d'un numéro de page)
TOC_LINE_REGEX = re.compile(r"\.{4,}\s*\d+\s*$")

# Référence officielle de loi béninoise (ex: LOI N° 2017-20 DU 20 AVRIL 2018)
LAW_REF_REGEX = re.compile(
    r"\b(LOI(?:\s+ORGANIQUE)?\s+N[°oº]?\s*\d{4}\s*-\s*\d+(?:\s+du\s+\d{1,2}(?:er)?\s+[A-Za-zÀ-ÿ]+\s+\d{4})?)",
    re.IGNORECASE,
)

FRENCH_DATE_REGEX = re.compile(
    r"\bdu\s+(\d{1,2})(?:er)?\s+([A-Za-zÀ-ÿ]+)\s+(\d{4})\b",
    re.IGNORECASE,
)

PORTANT_TITLE_REGEX = re.compile(
    r"\bportant\s+([^\n.]{5,140})",
    re.IGNORECASE,
)

BULLET_REGEX = re.compile(r"^(?:[-–—•▪\*]|\d+[\.°\)]|[a-z]\))\s+")

MIN_CHARS_PER_PAGE_FOR_TEXT = 80


@dataclass
class PdfExtractionResult:
    """Résultat brut de l'extraction texte d'un fichier PDF."""

    text: str
    page_count: int
    used_ocr: bool = False
    warnings: list[str] = field(default_factory=list)


@dataclass
class ParsedLawDocument:
    """Document juridique structuré prêt pour la prévisualisation ou l'ingestion."""

    articles: list[dict[str, Any]]
    detected_code_name: str
    detected_official_reference: str
    detected_promulgation_date: date | None
    total_structures: int
    warnings: list[str] = field(default_factory=list)


def _strip_repeated_headers_and_footers(pages_text: list[str]) -> str:
    """Supprime les en-têtes/pieds de page répétés sur de nombreuses pages."""
    if len(pages_text) >= 4:
        line_counts: Counter[str] = Counter()
        for page_text in pages_text:
            seen_on_page = {
                line.strip()
                for line in page_text.splitlines()
                if 2 <= len(line.strip()) <= 120
            }
            for line in seen_on_page:
                line_counts[line] += 1

        threshold = max(3, int(len(pages_text) * 0.35))
        repeated = {
            line
            for line, count in line_counts.items()
            if count >= threshold
            and not STRUCTURE_REGEX.match(line)
            and not ARTICLE_HEADER_REGEX.match(line)
        }
    else:
        repeated = set()

    cleaned_pages: list[str] = []
    for page_text in pages_text:
        kept_lines: list[str] = []
        for raw_line in page_text.splitlines():
            stripped = raw_line.strip()
            if stripped in repeated:
                continue
            # Numéros de page isolés : ex "[12]", "12", "- 12 -"
            if re.match(r"^(?:\[\s*\d+\s*\]|[-–—]?\s*\d{1,4}\s*[-–—]?)$", stripped):
                continue
            kept_lines.append(raw_line)
        cleaned_pages.append("\n".join(kept_lines))

    return "\n\n".join(cleaned_pages).replace("\x0c", "\n")


def _normalize_article_body(text: str) -> str:
    """Normalise les retours ligne et césures sans tronquer le texte normatif."""
    text = re.sub(r"([a-zA-ZÀ-ÖØ-öø-ÿ]+)-\n\s*([a-zA-ZÀ-ÖØ-öø-ÿ]+)", r"\1\2", text)
    raw_lines = [line.strip() for line in text.splitlines()]
    paragraphs: list[str] = []
    current_tokens: list[str] = []

    for line in raw_lines:
        if not line:
            if current_tokens:
                prev_token = current_tokens[-1]
                if re.search(r"[\.:;!?»\"]\s*$", prev_token):
                    paragraphs.append(" ".join(current_tokens))
                    current_tokens = []
            continue

        if not current_tokens:
            norm_line = BULLET_REGEX.sub(
                lambda m: "- " if m.group(0).strip() in {"-", "–", "—", "•", "▪", "*"} else m.group(0),
                line,
            )
            current_tokens.append(norm_line)
        else:
            prev_token = current_tokens[-1]
            ends_sentence = bool(re.search(r"[\.:;!?»\"]\s*$", prev_token))
            starts_bullet = bool(BULLET_REGEX.match(line))
            if starts_bullet and ends_sentence:
                paragraphs.append(" ".join(current_tokens))
                current_tokens = []
                norm_line = BULLET_REGEX.sub(
                    lambda m: "- " if m.group(0).strip() in {"-", "–", "—", "•", "▪", "*"} else m.group(0),
                    line,
                )
                current_tokens.append(norm_line)
            else:
                current_tokens.append(line)

    if current_tokens:
        paragraphs.append(" ".join(current_tokens))

    clean_paras = [" ".join(p.split()) for p in paragraphs if p.strip()]
    return "\n\n".join(clean_paras).strip()


def _parse_french_date(text: str) -> date | None:
    """Extrait la première date française valide (ex: 'du 20 avril 2018')."""
    match = FRENCH_DATE_REGEX.search(text)
    if not match:
        return None
    day = int(match.group(1))
    month_name = match.group(2).strip().lower()
    year = int(match.group(3))
    month = FRENCH_MONTHS.get(month_name)
    if not month:
        return None
    try:
        return date(year, month, day)
    except ValueError:
        return None


def _detect_metadata(raw_text: str, filename: str = "") -> tuple[str, str, date | None]:
    """Détecte le nom du code/loi, sa référence officielle et sa date depuis l'en-tête."""
    header_sample = raw_text[:6000]

    # 1. Référence officielle
    ref_match = LAW_REF_REGEX.search(header_sample)
    if ref_match:
        official_ref = " ".join(ref_match.group(1).split())
        official_ref = re.sub(r"\s*-\s*", "-", official_ref)
        official_ref = re.sub(r"^LOI\b", "Loi", official_ref, flags=re.IGNORECASE)
        official_ref = re.sub(r"\bN[°oº]?\s*", "N° ", official_ref, flags=re.IGNORECASE)
    else:
        stem = Path(filename).stem if filename else "Loi importée"
        official_ref = re.sub(r"[_-]+", " ", stem).strip().title() or "Loi importée"

    # 2. Date de promulgation
    promulgation_date = _parse_french_date(header_sample)

    # 3. Nom lisible du code / texte
    lowered = header_sample.lower()
    if "code du numérique" in lowered or "code du numerique" in lowered:
        code_name = "Code du numérique"
    else:
        portant_match = PORTANT_TITLE_REGEX.search(header_sample)
        if portant_match:
            candidate = " ".join(portant_match.group(1).split()).strip(" ,;:")
            code_name = candidate[:1].upper() + candidate[1:] if candidate else official_ref
        else:
            stem = Path(filename).stem if filename else ""
            code_name = re.sub(r"[_-]+", " ", stem).strip().title() or official_ref

    return code_name[:255], official_ref[:255], promulgation_date


def _remove_toc_block(text: str) -> tuple[str, int]:
    """Écarte les lignes de sommaire à points de suite avant le corps normatif."""
    lines = text.splitlines()
    toc_indices = [i for i, line in enumerate(lines) if TOC_LINE_REGEX.search(line)]
    if len(toc_indices) < 3:
        return text, 0

    last_toc_idx = max(toc_indices)
    # Ne supprimer que si le sommaire se situe dans le premier tiers du document
    if last_toc_idx > len(lines) * 0.4:
        return text, 0

    kept = lines[last_toc_idx + 1 :]
    return "\n".join(kept), last_toc_idx + 1


async def _ocr_pdf_with_gemini(pdf_bytes: bytes, gemini_client: GeminiClient) -> str:
    """Extrait le texte d'un PDF scanné via Gemini multimodal."""
    genai_client = gemini_client.client
    if not genai_client:
        raise ValueError(
            "Ce PDF semble scanné (aucun texte sélectionnable) et GEMINI_API_KEY n'est pas configurée pour l'OCR."
        )

    prompt = (
        "Tu es un outil de transcription juridique fidèle. "
        "Extrais intégralement le texte français de ce document PDF officiel béninois, "
        "en conservant exactement les titres hiérarchiques (LIVRE, TITRE, CHAPITRE, SECTION) "
        "et chaque numéro d'article sous la forme 'Article X : ...' sans résumer ni omettre de phrase."
    )
    contents: Any = [
        types.Part.from_bytes(data=pdf_bytes, mime_type="application/pdf"),
        types.Part.from_text(text=prompt),
    ]
    response, _used_model = await run_gemini_with_fallback(
        lambda model_name: genai_client.models.generate_content(
            model=model_name,
            contents=contents,
            config=types.GenerateContentConfig(temperature=0.0),
        ),
        models=get_settings().get_text_model_candidates(),
        cooldown_seconds=get_settings().GEMINI_MODEL_COOLDOWN_SECONDS,
    )
    return (response.text or "").strip()


async def extract_text_from_pdf(
    pdf_path: str | Path,
    gemini_client: GeminiClient | None = None,
) -> PdfExtractionResult:
    """Valide et extrait le texte d'un fichier PDF (pypdf puis repli OCR Gemini si scanné)."""
    settings = get_settings()
    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"Fichier PDF introuvable : {path}")

    max_bytes = settings.MAX_CORPUS_PDF_SIZE_MB * 1024 * 1024
    file_size = path.stat().st_size
    if file_size > max_bytes:
        raise ValueError(
            f"Le fichier PDF dépasse la taille maximale autorisée ({settings.MAX_CORPUS_PDF_SIZE_MB} Mo)."
        )

    pdf_bytes = path.read_bytes()
    if not pdf_bytes.startswith(b"%PDF-"):
        raise ValueError("Le fichier fourni n'est pas un PDF valide (en-tête %PDF- manquant).")

    reader = PdfReader(str(path))
    if reader.is_encrypted:
        raise ValueError("Le fichier PDF est chiffré/protégé par mot de passe et ne peut pas être lu.")

    page_count = len(reader.pages)
    if page_count == 0:
        raise ValueError("Le fichier PDF ne contient aucune page.")

    pages_text: list[str] = []
    for page in reader.pages:
        try:
            pages_text.append(page.extract_text() or "")
        except Exception as exc:  # noqa: BLE001
            logger.warning("Extraction texte ignorée sur une page PDF: %s", exc)
            pages_text.append("")

    combined_raw = _strip_repeated_headers_and_footers(pages_text)
    useful_chars = len(re.sub(r"\s+", "", combined_raw))
    avg_chars = useful_chars / max(1, page_count)

    warnings: list[str] = []
    used_ocr = False

    if avg_chars < MIN_CHARS_PER_PAGE_FOR_TEXT:
        client = gemini_client or GeminiClient()
        ocr_text = await _ocr_pdf_with_gemini(pdf_bytes, client)
        if len(re.sub(r"\s+", "", ocr_text)) < 50:
            raise ValueError(
                "Impossible d'extraire un texte exploitable de ce PDF (même après OCR)."
            )
        combined_raw = ocr_text
        used_ocr = True
        warnings.append(
            "PDF scanné détecté : le texte a été extrait automatiquement par OCR Gemini. "
            "Vérifiez attentivement les articles ci-dessous avant l'indexation."
        )

    return PdfExtractionResult(
        text=combined_raw,
        page_count=page_count,
        used_ocr=used_ocr,
        warnings=warnings,
    )


def parse_benin_law_text(
    raw_text: str,
    filename: str = "",
    initial_warnings: list[str] | None = None,
) -> ParsedLawDocument:
    """Découpe un texte légal brut en métadonnées, hiérarchie et articles complets (RG-JUR3)."""
    warnings = list(initial_warnings or [])
    code_name, official_ref, promulgation_date = _detect_metadata(raw_text, filename=filename)

    body_text, skipped_toc_lines = _remove_toc_block(raw_text)
    if skipped_toc_lines > 0:
        warnings.append(
            f"Sommaire détecté et ignoré automatiquement ({skipped_toc_lines} lignes liminaires)."
        )

    events: list[tuple[str, str, str, int, int, re.Match[str]]] = []
    for match in STRUCTURE_REGEX.finditer(body_text):
        events.append(
            ("STRUCT", match.group(1).upper(), match.group(2).upper(), match.start(), match.end(), match)
        )
    for match in ARTICLE_HEADER_REGEX.finditer(body_text):
        art_num = re.sub(r"\s+", " ", match.group(1).strip())
        events.append(("ART", art_num, "", match.start(), match.end(), match))

    events.sort(key=lambda item: item[3])

    current_livre: str | None = None
    current_titre: str | None = None
    current_chapitre: str | None = None
    current_section: str | None = None
    structures_seen: set[tuple[str | None, str | None, str | None, str | None]] = set()

    articles_by_num: dict[str, dict[str, Any]] = {}
    duplicate_numbers: list[str] = []

    for idx, (ev_type, val1, val2, _start, _end, match_obj) in enumerate(events):
        if ev_type == "STRUCT":
            struct_title = (match_obj.group(3) or "").strip()
            label = f"{val1} {val2}"
            if struct_title:
                label = f"{label} : {struct_title}"
            if val1 == "LIVRE":
                current_livre = label
                current_titre = None
                current_chapitre = None
                current_section = None
            elif val1 == "TITRE":
                current_titre = label
                current_chapitre = None
                current_section = None
            elif val1 == "CHAPITRE":
                current_chapitre = label
                current_section = None
            elif val1 == "SECTION":
                current_section = label
            continue

        art_num = val1
        next_start = events[idx + 1][3] if idx + 1 < len(events) else len(body_text)
        post_match = body_text[match_obj.end() : next_start]
        first_line_tail = (match_obj.group(3) or "").strip()

        raw_lines = post_match.splitlines()
        if raw_lines and not raw_lines[0].strip():
            raw_lines = raw_lines[1:]

        title: str | None = None
        content_source = post_match

        if first_line_tail:
            # Si la queue de ligne est courte et sans ponctuation finale de phrase longue, la traiter comme titre
            if len(first_line_tail) <= 120 and not first_line_tail.endswith((".", ";", ":")):
                title = first_line_tail
                content_source = "\n".join(raw_lines)
            elif len(first_line_tail) <= 120 and raw_lines and not raw_lines[0].strip():
                title = first_line_tail
                content_source = "\n".join(raw_lines[1:])
            else:
                content_source = f"{first_line_tail}\n" + "\n".join(raw_lines)

        full_content = _normalize_article_body(content_source)
        if not full_content and title:
            full_content = title
            title = None

        if not full_content:
            continue

        hierarchy_key = (current_livre, current_titre, current_chapitre, current_section)
        if any(hierarchy_key):
            structures_seen.add(hierarchy_key)

        hierarchy_path = " > ".join([p for p in hierarchy_key if p])
        article_dict: dict[str, Any] = {
            "article_number": art_num,
            "title": title,
            "full_content": full_content,
            "is_in_force": True,
            "hierarchy": {
                "livre": current_livre,
                "titre": current_titre,
                "chapitre": current_chapitre,
                "section": current_section,
                "path": hierarchy_path,
            },
        }

        if art_num in articles_by_num:
            duplicate_numbers.append(art_num)
            # Conserver la version la plus longue (évite qu'une mention résiduelle de sommaire écrase le vrai corps)
            if len(full_content) >= len(articles_by_num[art_num]["full_content"]):
                articles_by_num[art_num] = article_dict
        else:
            articles_by_num[art_num] = article_dict

    articles = list(articles_by_num.values())
    if duplicate_numbers:
        unique_dups = sorted(set(duplicate_numbers))[:10]
        warnings.append(
            f"Articles détectés plusieurs fois (version la plus complète conservée) : "
            f"{', '.join(unique_dups)}."
        )

    if not articles:
        warnings.append(
            "Aucun article structuré ('Article 1er :', 'Article 2 :', etc.) n'a été détecté dans ce document."
        )
    elif len(articles) < 3:
        warnings.append(
            f"Seulement {len(articles)} article(s) détecté(s). Vérifiez qu'il s'agit bien d'un texte normatif complet ou d'une loi modificative."
        )

    return ParsedLawDocument(
        articles=articles,
        detected_code_name=code_name,
        detected_official_reference=official_ref,
        detected_promulgation_date=promulgation_date,
        total_structures=len(structures_seen),
        warnings=warnings,
    )
