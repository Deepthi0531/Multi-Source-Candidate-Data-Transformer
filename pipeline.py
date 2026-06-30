"""
pipeline.py
===========
Core ingestion, identity resolution, conflict merging, and projection engine
for the Multi-Source Candidate Data Transformer.

Architecture stages (in order):
  1. Ingestion Layer          — reads raw disparate source files via generators
  2. Normalization Layer      — converts raw fields to clean canonical standards
  3. Identity Resolution      — matches records to existing candidate entities
  4. Data Merge Engine        — resolves conflicts via Source Authority Matrix
  5. Projection Layer         — reshapes canonical model per runtime config
  6. Validation & Output      — enforces on_missing policy and structural rules

Design rules:
  - Generators (``yield``) are used throughout ingestion for memory efficiency.
  - No field is ever invented; absent values stay None and are flagged.
  - Every mutation to the canonical profile is accompanied by a provenance record.
  - All exceptions inside per-field processing are caught and turned into
    (None, 0.0, 'invalid_input') outcomes so the rest of the file keeps running.
"""

from __future__ import annotations

import csv
import json
import logging
import re
import sys
from pathlib import Path
from typing import Any, Dict, Generator, Iterable, List, Optional, Tuple

from models import (
    CanonicalProfile,
    EducationEntry,
    ExperienceEntry,
    FieldSpec,
    Links,
    Location,
    OnMissingPolicy,
    RuntimeConfig,
    Skill,
    SourceAuthorityMatrix,
)
from normalizers import (
    canonicalize_skill,
    deduplicate_skills,
    normalize_country,
    normalize_date,
    normalize_email,
    normalize_name,
    normalize_phone,
    normalize_string,
)

logger = logging.getLogger(__name__)


# ============================================================================
# Custom Exceptions
# ============================================================================


class MissingRequiredFieldError(RuntimeError):
    """Raised by the Validation Broker when on_missing='error' and a required
    field is absent in the projected output."""

    def __init__(self, field: str) -> None:
        super().__init__(
            f"Required field '{field}' is missing from the canonical profile "
            "and on_missing policy is set to 'error'."
        )
        self.field = field


class InvalidSourceFormatError(ValueError):
    """Raised when an ingested source file cannot be parsed into the expected
    raw dictionary shape."""


# ============================================================================
# Stage 1 — Ingestion Layer
# ============================================================================


def _load_json(path: Path) -> Any:
    """Read and parse a JSON file, raising a descriptive error on failure."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise InvalidSourceFormatError(f"JSON parse error in '{path}': {exc}") from exc


def ingest_ats_source(path: Path) -> Generator[Dict[str, Any], None, None]:
    """
    Ingestion adapter for ATS (Applicant Tracking System) JSON files.

    Expected format: a JSON array of candidate objects.
    Yields one raw dict per candidate, tagged with ``_source_label``.
    """
    raw = _load_json(path)
    if not isinstance(raw, list):
        raise InvalidSourceFormatError(
            f"ATS source '{path}' must be a JSON array; got {type(raw).__name__}."
        )
    for record in raw:
        if not isinstance(record, dict):
            logger.warning("Skipping non-dict ATS record: %r", record)
            continue
        record["_source_label"] = "ats"
        yield record


def ingest_github_source(path: Path) -> Generator[Dict[str, Any], None, None]:
    """
    Ingestion adapter for GitHub profile JSON files.

    Expected format: a single JSON object (one profile per file).
    Yields a single raw dict tagged with ``_source_label``.
    """
    raw = _load_json(path)
    if not isinstance(raw, dict):
        raise InvalidSourceFormatError(
            f"GitHub source '{path}' must be a JSON object; got {type(raw).__name__}."
        )
    raw["_source_label"] = "github"
    yield raw


def ingest_csv_source(path: Path) -> Generator[Dict[str, Any], None, None]:
    """
    Ingestion adapter for Recruiter CSV export data.
    
    Expected headers: name, email, phone, current_company, title, skills
    Yields rows as dictionaries on-the-fly to remain memory-efficient.
    """
    if not path.exists():
        raise InvalidSourceFormatError(f"CSV source path does not exist: '{path}'")
        
    try:
        with open(path, mode="r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames:
                raise InvalidSourceFormatError(f"CSV file '{path}' contains no headers.")
                
            for row in reader:
                if not any(row.values()):
                    continue
                record = dict(row)
                record["_source_label"] = "recruiter_csv"
                yield record
    except Exception as exc:
        raise InvalidSourceFormatError(f"CSV parse error in '{path}': {exc}") from exc


def ingest_sources(
    source_paths: List[Tuple[str, Path]],
) -> Generator[Dict[str, Any], None, None]:
    """
    Unified ingestion entry-point. Dispatches each path to the correct
    source-specific adapter based on the source type label.
    """
    _adapters = {
        "ats": ingest_ats_source,
        "github": ingest_github_source,
        "recruiter_csv": ingest_csv_source,
    }
    for source_type, path in source_paths:
        adapter = _adapters.get(source_type)
        if adapter is None:
            logger.warning(
                "No adapter registered for source type '%s'; skipping.", source_type
            )
            continue
        try:
            yield from adapter(path)
        except (InvalidSourceFormatError, OSError) as exc:
            logger.error("Failed to ingest '%s': %s", path, exc)


# ============================================================================
# Stage 2 — Normalization / Standardization Layer
# ============================================================================


def _safe_normalize(
    fn, raw_value, field_name: str, source: str, profile: CanonicalProfile
):
    """
    Wrap any normalizer call in a defensive try/except.
    """
    try:
        return fn(raw_value)
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Normalizer error on field '%s' from source '%s': %s",
            field_name,
            source,
            exc,
        )
        return (None, 0.0, "invalid_input")


def normalize_ats_record(raw: Dict[str, Any]) -> CanonicalProfile:
    """
    Normalize a raw ATS record into a partial CanonicalProfile.
    """
    source = "ats"
    cid = raw.get("candidate_id", f"ats_{id(raw)}")
    profile = CanonicalProfile(candidate_id=cid)

    # --- full_name ---
    name_val, _, method = _safe_normalize(
        normalize_name, raw.get("name"), "full_name", source, profile
    )
    profile.full_name = name_val
    profile.add_provenance("full_name", source, method)

    # --- email ---
    email_val, _, method = _safe_normalize(
        normalize_email, raw.get("email_address"), "emails", source, profile
    )
    if email_val:
        profile.emails = [email_val]
        profile.add_provenance("emails", source, method)

    # --- phone ---
    phone_val, _, method = _safe_normalize(
        normalize_phone, raw.get("phone_raw"), "phones", source, profile
    )
    if phone_val:
        profile.phones = [phone_val]
        profile.add_provenance("phones", source, method)

    # --- location ---
    country_val, _, c_method = _safe_normalize(
        normalize_country, raw.get("country_name"), "location.country", source, profile
    )
    city_val, _, city_method = _safe_normalize(
        normalize_string, raw.get("city_name"), "location.city", source, profile
    )
    profile.location = Location(
        city=city_val,
        country=country_val,
    )
    if country_val:
        profile.add_provenance("location.country", source, c_method)
    if city_val:
        profile.add_provenance("location.city", source, city_method)

    # --- experience ---
    org, _, _ = _safe_normalize(
        normalize_string,
        raw.get("organization"),
        "experience[].company",
        source,
        profile,
    )
    title, _, _ = _safe_normalize(
        normalize_string, raw.get("role_title"), "experience[].title", source, profile
    )
    if org or title:
        profile.experience = [ExperienceEntry(company=org, title=title)]
        profile.add_provenance("experience", source, "direct_map")

    return profile


def normalize_github_record(raw: Dict[str, Any]) -> CanonicalProfile:
    """
    Normalize a raw GitHub profile record into a partial CanonicalProfile.
    """
    source = "github"
    login = raw.get("login", "github_unknown")
    profile = CanonicalProfile(candidate_id=f"github_{login}")

    # --- full_name ---
    name_val, _, method = _safe_normalize(
        normalize_name, raw.get("name"), "full_name", source, profile
    )
    profile.full_name = name_val
    profile.add_provenance("full_name", source, method)

    # --- email ---
    email_val, _, method = _safe_normalize(
        normalize_email, raw.get("email"), "emails", source, profile
    )
    if email_val:
        profile.emails = [email_val]
        profile.add_provenance("emails", source, method)

    # --- phone ---
    phone_val, phone_conf, method = _safe_normalize(
        normalize_phone, raw.get("phone"), "phones", source, profile
    )
    if phone_val and phone_conf > 0:
        profile.phones = [phone_val]
        profile.add_provenance("phones", source, method)
    else:
        bad_phone = raw.get("phone")
        if bad_phone:
            logger.info(
                "GitHub phone field '%s' is not a valid phone number; skipping.",
                bad_phone,
            )
        profile.add_provenance("phones", source, "invalid_input")

    # --- github link ---
    profile.links = Links(github=f"https://github.com/{login}")
    profile.add_provenance("links.github", source, "direct_map")

    # --- headline (from bio) ---
    bio_val, _, method = _safe_normalize(
        normalize_string, raw.get("bio"), "headline", source, profile
    )
    profile.headline = bio_val
    if bio_val:
        profile.add_provenance("headline", source, method)

    # --- skills ---
    raw_skills: List[str] = raw.get("skills_extracted", [])
    skill_tuples: List[Tuple[str, float, List[str]]] = []
    for s in raw_skills:
        canonical, conf, method = _safe_normalize(
            canonicalize_skill, s, "skills", source, profile
        )
        if canonical:
            skill_tuples.append((canonical, conf, [source]))
    deduped = deduplicate_skills(skill_tuples)
    profile.skills = [
        Skill(name=n, confidence=c, sources=srcs) for n, c, srcs in deduped
    ]
    if profile.skills:
        profile.add_provenance("skills", source, "taxonomy_normalised")

    # --- experience ---
    history: List[Dict[str, Any]] = raw.get("history", [])
    entries: List[ExperienceEntry] = []
    for job in history:
        company, _, _ = _safe_normalize(
            normalize_string,
            job.get("company"),
            "experience[].company",
            source,
            profile,
        )
        title, _, _ = _safe_normalize(
            normalize_string, job.get("role"), "experience[].title", source, profile
        )
        start_val, _, start_method = _safe_normalize(
            normalize_date, job.get("start"), "experience[].start", source, profile
        )
        end_val, _, end_method = _safe_normalize(
            normalize_date, job.get("end"), "experience[].end", source, profile
        )
        entries.append(
            ExperienceEntry(
                company=company,
                title=title,
                start=start_val,
                end=end_val,
            )
        )
        if start_method == "relative_sentinel":
            profile.add_provenance("experience[].start", source, "relative_sentinel")
        if end_method == "relative_sentinel":
            profile.add_provenance("experience[].end", source, "relative_sentinel")
    profile.experience = entries
    if entries:
        profile.add_provenance("experience", source, "direct_map")

    return profile


def normalize_csv_record(raw: Dict[str, Any]) -> CanonicalProfile:
    """
    Normalize a raw Recruiter CSV record into a partial CanonicalProfile.
    """
    source = "recruiter_csv"
    email_hint = raw.get("email", "")
    cid = f"csv_{hash(email_hint) & 0xfffffff}"
    profile = CanonicalProfile(candidate_id=cid)

    # --- full_name ---
    name_val, _, method = _safe_normalize(
        normalize_name, raw.get("name"), "full_name", source, profile
    )
    profile.full_name = name_val
    profile.add_provenance("full_name", source, method)

    # --- email ---
    email_val, _, method = _safe_normalize(
        normalize_email, raw.get("email"), "emails", source, profile
    )
    if email_val:
        profile.emails = [email_val]
        profile.add_provenance("emails", source, method)

    # --- phone ---
    phone_val, _, method = _safe_normalize(
        normalize_phone, raw.get("phone"), "phones", source, profile
    )
    if phone_val:
        profile.phones = [phone_val]
        profile.add_provenance("phones", source, method)

    # --- experience ---
    company, _, _ = _safe_normalize(normalize_string, raw.get("current_company"), "experience[].company", source, profile)
    title, _, _ = _safe_normalize(normalize_string, raw.get("title"), "experience[].title", source, profile)
    if company or title:
        profile.experience = [ExperienceEntry(company=company, title=title)]
        profile.add_provenance("experience", source, "direct_map")

    # --- skills ---
    raw_skills_str = raw.get("skills", "")
    if raw_skills_str:
        raw_skills = [s.strip() for s in raw_skills_str.split(",") if s.strip()]
        skill_tuples: List[Tuple[str, float, List[str]]] = []
        for s in raw_skills:
            canonical, conf, method = _safe_normalize(
                canonicalize_skill, s, "skills", source, profile
            )
            if canonical:
                skill_tuples.append((canonical, conf, [source]))
        deduped = deduplicate_skills(skill_tuples)
        profile.skills = [
            Skill(name=n, confidence=c, sources=srcs) for n, c, srcs in deduped
        ]
        if profile.skills:
            profile.add_provenance("skills", source, "taxonomy_normalised")

    return profile


def normalize_record(raw: Dict[str, Any]) -> CanonicalProfile:
    """
    Dispatch a raw record to the correct normalizer based on its ``_source_label``.
    """
    label = raw.get("_source_label", "")
    if label == "ats":
        return normalize_ats_record(raw)
    if label == "github":
        return normalize_github_record(raw)
    if label == "recruiter_csv":
        return normalize_csv_record(raw)
    raise ValueError(f"Unknown source label: '{label}'")


# ============================================================================
# Stage 3 — Identity Resolution Broker
# ============================================================================


class IdentityBroker:
    """
    Maintains an in-memory registry of known candidate profiles, keyed by
    normalised email address.
    """

    def __init__(self) -> None:
        self._email_index: Dict[str, str] = {}
        self._registry: Dict[str, CanonicalProfile] = {}

    def resolve(self, partial: CanonicalProfile) -> Optional[CanonicalProfile]:
        for email in partial.emails:
            existing_id = self._email_index.get(email.lower())
            if existing_id:
                logger.debug(
                    "Identity resolved: email '%s' matched existing profile '%s'.",
                    email,
                    existing_id,
                )
                return self._registry[existing_id]
        return None

    def register(self, profile: CanonicalProfile) -> None:
        self._registry[profile.candidate_id] = profile
        for email in profile.emails:
            self._email_index[email.lower()] = profile.candidate_id

    def update_email_index(self, profile: CanonicalProfile) -> None:
        for email in profile.emails:
            self._email_index[email.lower()] = profile.candidate_id

    def all_profiles(self) -> Generator[CanonicalProfile, None, None]:
        yield from self._registry.values()


# ============================================================================
# Stage 4 — Data Merge Engine
# ============================================================================


def _merge_scalar(
    field: str,
    existing_value: Any,
    incoming_value: Any,
    existing_source: str,
    incoming_source: str,
    sam: SourceAuthorityMatrix,
) -> Tuple[Any, str]:
    if existing_value is None:
        return (incoming_value, incoming_source)
    if incoming_value is None:
        return (existing_value, existing_source)
    winning_source, winning_value = sam.winner(
        field,
        {existing_source: existing_value, incoming_source: incoming_value},
    )
    return (winning_value, winning_source)


def merge_profiles(
    base: CanonicalProfile,
    incoming: CanonicalProfile,
    sam: SourceAuthorityMatrix,
) -> CanonicalProfile:
    """
    Merge ``incoming`` into ``base`` using the Source Authority Matrix.
    """
    incoming_src = incoming.provenance[0].source if incoming.provenance else "unknown"
    base_src = base.provenance[0].source if base.provenance else "unknown"

    # --- full_name ---
    winner_name, winner_src = _merge_scalar(
        "full_name", base.full_name, incoming.full_name, base_src, incoming_src, sam
    )
    if winner_name != base.full_name:
        base.full_name = winner_name
        base.add_provenance("full_name", winner_src, "authority_merge")

    # --- emails ---
    merged_emails = list(dict.fromkeys(base.emails + incoming.emails))
    if merged_emails != base.emails:
        base.emails = merged_emails
        base.add_provenance("emails", incoming_src, "union_merge")

    # --- phones ---
    incoming_phones = [p for p in incoming.phones if p not in base.phones]
    if incoming_phones:
        if sam.score("phones", incoming_src) >= sam.score("phones", base_src):
            base.phones = incoming.phones + [p for p in base.phones if p not in incoming.phones]
        else:
            base.phones = base.phones + incoming_phones
        base.add_provenance("phones", incoming_src, "authority_merge")

    # --- location ---
    if base.location.city is None and incoming.location.city:
        base.location.city = incoming.location.city
        base.add_provenance("location.city", incoming_src, "authority_merge")
    if base.location.country is None and incoming.location.country:
        base.location.country = incoming.location.country
        base.add_provenance("location.country", incoming_src, "authority_merge")

    # --- links ---
    if not base.links.github and incoming.links.github:
        base.links.github = incoming.links.github
        base.add_provenance("links.github", incoming_src, "direct_map")
    if not base.links.linkedin and incoming.links.linkedin:
        base.links.linkedin = incoming.links.linkedin
        base.add_provenance("links.linkedin", incoming_src, "direct_map")

    # --- headline ---
    winner_hl, winner_src_hl = _merge_scalar(
        "headline", base.headline, incoming.headline, base_src, incoming_src, sam
    )
    if winner_hl != base.headline:
        base.headline = winner_hl
        base.add_provenance("headline", winner_src_hl, "authority_merge")

    # --- skills ---
    all_skill_tuples: List[Tuple[str, float, List[str]]] = [
        (s.name, s.confidence, s.sources) for s in base.skills
    ] + [(s.name, s.confidence, s.sources) for s in incoming.skills]
    if all_skill_tuples:
        deduped = deduplicate_skills(all_skill_tuples)
        base.skills = [Skill(name=n, confidence=c, sources=srcs) for n, c, srcs in deduped]
        base.add_provenance("skills", incoming_src, "union_merge")

    # --- experience ---
    base_exp_map: Dict[str, ExperienceEntry] = {
        (e.company or "").lower(): e for e in base.experience
    }
    for inc_entry in incoming.experience:
        key = (inc_entry.company or "").lower()
        if key in base_exp_map:
            existing = base_exp_map[key]
            if existing.title and inc_entry.title and existing.title != inc_entry.title:
                _, title_winner = _merge_scalar(
                    "title",
                    existing.title,
                    inc_entry.title,
                    base_src,
                    incoming_src,
                    sam,
                )
                existing.title = title_winner
                base.add_provenance("experience[].title", incoming_src, "authority_merge")
            if not existing.start and inc_entry.start:
                existing.start = inc_entry.start
                base.add_provenance("experience[].start", incoming_src, "authority_merge")
            if not existing.end and inc_entry.end:
                existing.end = inc_entry.end
                base.add_provenance("experience[].end", incoming_src, "authority_merge")
        else:
            base.experience.append(inc_entry)
            base_exp_map[key] = inc_entry
            base.add_provenance("experience", incoming_src, "authority_merge")

    base.provenance.extend(incoming.provenance)
    return base


# ============================================================================
# Stage 5 — Decoupled Projection Layer
# ============================================================================


_FULL_ARRAY_ATTR_RE = re.compile(r"^(\w+)\[\]\.(\w+)$")
_FULL_ARRAY_BARE_RE = re.compile(r"^(\w+)\[\]$")
_FULL_ARRAY_IDX_RE = re.compile(r"^(\w+)\[(\d+)\]$")

_SEG_ARRAY_IDX_RE = re.compile(r"^(\w+)\[(\d+)\]$")
_SEG_ARRAY_BARE_RE = re.compile(r"^(\w+)\[\]$")


def _resolve_path(data: Dict[str, Any], path: str) -> Any:
    if not path or not isinstance(data, dict):
        return None

    m = _FULL_ARRAY_ATTR_RE.match(path)
    if m:
        key, attr = m.group(1), m.group(2)
        lst = data.get(key)
        if isinstance(lst, list):
            return [item.get(attr) if isinstance(item, dict) else None for item in lst]
        return None

    m = _FULL_ARRAY_BARE_RE.match(path)
    if m:
        key = m.group(1)
        val = data.get(key)
        return val if isinstance(val, list) else None

    m = _FULL_ARRAY_IDX_RE.match(path)
    if m and "." not in path:
        key, idx = m.group(1), int(m.group(2))
        lst = data.get(key)
        if isinstance(lst, list) and idx < len(lst):
            return lst[idx]
        return None

    parts = path.split(".")
    current: Any = data

    for part in parts:
        if current is None:
            return None

        m_idx = _SEG_ARRAY_IDX_RE.match(part)
        if m_idx:
            key, idx = m_idx.group(1), int(m_idx.group(2))
            lst = current.get(key) if isinstance(current, dict) else None
            if isinstance(lst, list) and idx < len(lst):
                current = lst[idx]
            else:
                return None
            continue

        m_bare = _SEG_ARRAY_BARE_RE.match(part)
        if m_bare:
            key = m_bare.group(1)
            val = current.get(key) if isinstance(current, dict) else None
            current = val if isinstance(val, list) else None
            continue

        if isinstance(current, dict):
            current = current.get(part)
        else:
            return None

    return current


def _apply_projection_normalize(value: Any, hint: Optional[str]) -> Any:
    if hint is None or value is None:
        return value

    if hint == "E164":
        if isinstance(value, str):
            result, _, _ = normalize_phone(value)
            return result
        if isinstance(value, list):
            return [normalize_phone(v)[0] for v in value if normalize_phone(v)[0]]

    if hint == "canonical":
        if isinstance(value, str):
            name, _, _ = canonicalize_skill(value)
            return name
        if isinstance(value, list):
            return [canonicalize_skill(v)[0] for v in value if canonicalize_skill(v)[0]]

    return value


def project(
    profile: CanonicalProfile,
    config: RuntimeConfig,
) -> Dict[str, Any]:
    canonical_dict = profile.model_dump_output(
        include_confidence=config.include_confidence
    )
    output: Dict[str, Any] = {}

    for spec in config.fields:
        source_path = spec.from_path if spec.from_path else spec.path
        raw_value = _resolve_path(canonical_dict, source_path)
        
        # --- DEFENSIVE FIX FOR THE .STRIP() TYPE MISMATCH ---
        # If the schema path is looking for a string property (like 'skills') but 
        # encounters an internal metadata dictionary wrapper instead, extract the text string name.
        if isinstance(raw_value, list):
            processed_list = []
            for item in raw_value:
                if isinstance(item, dict) and "name" in item:
                    processed_list.append(item["name"])
                else:
                    processed_list.append(item)
            raw_value = processed_list
        elif isinstance(raw_value, dict) and "name" in raw_value:
            raw_value = raw_value["name"]
        # -----------------------------------------------------

        value = _apply_projection_normalize(raw_value, spec.normalize)

        if spec.type == "string" and isinstance(value, list):
            value = value[0] if value else None
        elif spec.type == "string[]" and isinstance(value, str):
            value = [value]

        output[spec.path] = value

    if config.include_confidence and "skills" not in output:
        output["skills"] = canonical_dict.get("skills", [])

    return output

# ============================================================================
# Stage 6 — Validation & Output Broker
# ============================================================================


def validate_and_emit(
    projected: Dict[str, Any],
    config: RuntimeConfig,
) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    policy = config.on_missing

    for spec in config.fields:
        value = projected.get(spec.path)
        is_missing = value is None or value == [] or value == ""

        if is_missing and spec.required:
            if policy == OnMissingPolicy.ERROR:
                raise MissingRequiredFieldError(spec.path)
            elif policy == OnMissingPolicy.OMIT:
                continue
            else:
                result[spec.path] = None
        elif is_missing and not spec.required:
            if policy == OnMissingPolicy.OMIT:
                continue
            else:
                result[spec.path] = None
        else:
            result[spec.path] = value

    for key, val in projected.items():
        if key not in result:
            result[key] = val

    return result


# ============================================================================
# Top-Level Pipeline Orchestrator
# ============================================================================


def run_pipeline(
    source_paths: List[Tuple[str, Path]],
    config: RuntimeConfig,
    sam: Optional[SourceAuthorityMatrix] = None,
) -> Generator[Dict[str, Any], None, None]:
    if sam is None:
        sam = SourceAuthorityMatrix()

    broker = IdentityBroker()

    # --- Stages 1–4: Ingest → Normalize → Resolve → Merge ---
    for raw in ingest_sources(source_paths):
        try:
            partial = normalize_record(raw)
        except Exception as exc:  # noqa: BLE001
            logger.error(
                "Failed to normalize record from '%s': %s",
                raw.get("_source_label"),
                exc,
            )
            continue

        existing = broker.resolve(partial)
        if existing is None:
            broker.register(partial)
        else:
            merge_profiles(existing, partial, sam)
            broker.update_email_index(existing)

    # --- Stages 5–6: Project → Validate → Emit ---
    for profile in broker.all_profiles():
        try:
            projected = project(profile, config)
            output = validate_and_emit(projected, config)
            yield output
        except MissingRequiredFieldError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.error(
                "Failed to project/emit profile '%s': %s", profile.candidate_id, exc
            )