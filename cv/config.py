"""Feedback profiles and configurable aspect/keyword lists.

Defaults live in code and are never modified. Custom edits are saved to aspects_config.json
(next to app.py); deleting that file restores the defaults.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_DIR / "aspects_config.json"
DEFAULT_PROFILE = "College / Student Feedback"


def K(s: str) -> list[str]:
    return [x.strip() for x in s.split(",") if x.strip()]


DEFAULT_PROFILES: dict[str, dict[str, list[str]]] = {
    DEFAULT_PROFILE: {
        "Teaching & Faculty": K("faculty, teacher, teaching, professor, lecture, instructor, mentor, explain, teaching staff, शिक्षक, शिक्षण, प्रोफेसर, अध्यापक, प्राध्यापक, पढ़ाई, पढ़ाते, शिकवतात, शिकवते, शिकवणे, padhai, padhate, sir, mam"),
        "Curriculum & Courses": K("syllabus, curriculum, course, course content, subject, elective, पाठ्यक्रम, अभ्यासक्रम, सिलेबस, विषय"),
        "Examinations": K("exam, examination, marks, grading, evaluation, assessment, result, परीक्षा, परीक्षेचे, निकाल, अंक"),
        "Infrastructure & Classrooms": K("classroom, class room, projector, building, infrastructure, furniture, bench, ventilation, lab, laboratory, laboratories, computer, equipment, कक्षा, क्लासरूम, प्रयोगशाला, कंप्यूटर, इमारत, वर्गखोली"),
        "Library": K("library, reading room, e-library, journals, ग्रंथालय, लाइब्रेरी, पुस्तकालय, वाचनालय"),
        "Hostel Facilities": K("hostel, hostel room, hostel facilities, hostel cleanliness, hostel washroom, hostel security, warden, room, laundry, water supply, water, geyser, electricity, power cut, security, guard, cctv, हॉस्टल, होस्टल, हॉस्टेल, छात्रावास, वसतिगृह, कमरा, कमरे, खोल्या, खोली, पानी, पाणी, वॉर्डन, वार्डन"),
        "Hostel Food & Mess": K("hostel food, hostel mess, mess food, mess menu, mess hall, dining hall, the mess, our mess, mess me, hostel ka khana, hostel me khana, मेस, मैस, हॉस्टल का खाना, हॉस्टल में खाना, छात्रावास का खाना, वसतिगृहातील जेवण, वसतिगृहात जेवण"),
        "Canteen & Food": K("canteen, cafeteria, food, snacks, lunch, meal, tea, coffee, khana, कैंटीन, कॅन्टीन, खाना, जेवण, नाश्ता, भोजन, चहा"),
        "Sports": K("sport, sports ground, sports equipment, sports facilities, ground, playground, gym, cricket, football, badminton, coach, coaching, tournament, खेल, खेळ, क्रीड़ा, क्रीडा, मैदान, जिम, कोच"),
        "Other Extracurricular Activities": K("event, fest, festival, workshop, seminar, club, hackathon, competition, cultural, nss, ncc, annual day, कार्यक्रम, स्पर्धा, कार्यशाळा, उत्सव"),
        "Campus Cleanliness": K("cleanliness, hygiene, garbage, litter, dustbin, washroom, toilet, sanitation, safai, स्वच्छता, सफाई, गंदगी, शौचालय"),
        "Transport": K("bus, transport, college bus, shuttle, parking, route, परिवहन, पार्किंग, वाहतूक"),
        "Administration & Office": K("administration, admin, office, office staff, clerk, admission, registrar, प्रशासन, कार्यालय, ऑफिस, प्रवेश"),
        "Placement & Career": K("placement, recruit, recruitment, internship, package, interview, job, career, company, companies, campus drive, प्लेसमेंट, नौकरी, कंपनी, कंपनियाँ, कंपन्या, मुलाखत, इंटर्नशिप"),
        "Internet & Wi-Fi": K("wifi, wi-fi, internet, network, broadband, bandwidth, connectivity, वाईफाई, वाई-फाई, इंटरनेट, नेटवर्क"),
        "Fees & Scholarships": K("fee, fees, tuition, scholarship, charges, फीस, शुल्क, फी, स्कॉलरशिप, शिष्यवृत्ती"),
    },
    "Course & Teacher Evaluation": {
        "Teaching Quality": K("teacher, instructor, professor, teaching, explain, teaching style, lecture, clarity"),
        "Course Content": K("content, syllabus, curriculum, topics, course, relevant, outdated"),
        "Learning Materials": K("notes, slides, materials, textbook, resources, recordings"),
        "Assignments & Workload": K("assignment, homework, workload, deadline, project, quiz, submission"),
        "Assessment & Grading": K("exam, test, grading, marks, evaluation, grades"),
        "Pace & Difficulty": K("pace, difficulty, difficult, too fast, too slow, level"),
        "Interaction & Support": K("doubt, interaction, discussion, office hours, approachable, support, q&a"),
    },
    "Hostel & Campus Facilities": {
        "Hostel Rooms": K("hostel, room, bed, furniture, cupboard, hostel room"),
        "Hostel Food & Mess": K("mess, hostel food, mess food, dining hall, menu"),
        "Water & Electricity": K("water, electricity, power, geyser, power cut, hot water"),
        "Security & Safety": K("security, guard, cctv, safety, safe, curfew, warden"),
        "Cleanliness": K("cleanliness, washroom, toilet, hygiene, garbage, housekeeping"),
        "Wi-Fi & Internet": K("wifi, wi-fi, internet, network, connectivity"),
        "Sports Facilities": K("sports, ground, gym, court, sports equipment, playground"),
        "Library & Study Spaces": K("library, reading room, study room, study hall"),
        "Transport & Parking": K("bus, transport, parking, shuttle"),
        "Medical & Health": K("medical, doctor, clinic, first aid, ambulance, health"),
    },
    "Event Feedback": {
        "Organization & Management": K("organized, organised, management, coordination, volunteers, planning, organization"),
        "Speakers & Content": K("speaker, session, content, talk, presentation, topic, keynote"),
        "Venue & Facilities": K("venue, hall, seating, audio, sound, mic, projector, ventilation"),
        "Food & Refreshments": K("food, lunch, snacks, refreshments, tea, coffee"),
        "Registration & Entry": K("registration, entry, check-in, ticket, queue, pass"),
        "Timing & Schedule": K("timing, schedule, delay, delayed, on time, duration, late"),
        "Value & Engagement": K("value, engaging, fun, interactive, networking, prizes, worth"),
    },
    "Customer Reviews / Service": {
        "Product Quality": K("quality, product, durable, build, material, defect, defective, broken"),
        "Customer Service": K("service, support, staff, agent, helpdesk, representative, response, customer care"),
        "Delivery & Shipping": K("delivery, delivered, shipping, courier, arrived, packaging"),
        "Price & Value": K("price, cost, expensive, cheap, value, worth, discount, money"),
        "Website / App Experience": K("app, website, site, checkout, login, interface, payment"),
        "Returns & Refunds": K("return, refund, replacement, exchange, warranty, cancel, cancellation"),
    },
}


def parse_keywords(text: str) -> list[str]:
    """'a, b\\nc' -> ['a', 'b', 'c'] (lower-cased, de-duplicated, order kept)."""
    seen, out = set(), []
    for k in re.split(r"[,\n;]", str(text or "")):
        k = k.strip()
        if k and k.lower() not in seen:
            seen.add(k.lower())
            out.append(k)
    return out


def keywords_to_str(kws: list[str]) -> str:
    return ", ".join(kws)


def load_profiles(path: Path = CONFIG_PATH) -> dict[str, dict[str, list[str]]]:
    """Defaults, overlaid with any profiles saved by the admin."""
    profiles = {n: {a: list(k) for a, k in p.items()} for n, p in DEFAULT_PROFILES.items()}
    try:
        if Path(path).exists():
            saved = json.loads(Path(path).read_text(encoding="utf-8")).get("profiles", {})
            for name, aspects in saved.items():
                if isinstance(aspects, dict) and aspects:
                    profiles[name] = {str(a): [str(x) for x in kws] for a, kws in aspects.items()}
    except (OSError, ValueError):
        pass  # corrupted file: fall back to defaults silently
    return profiles


def save_profiles(profiles: dict[str, dict[str, list[str]]], path: Path = CONFIG_PATH) -> None:
    """Persist only profiles that differ from the built-in defaults."""
    custom = {n: p for n, p in profiles.items() if DEFAULT_PROFILES.get(n) != p}
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps({"profiles": custom}, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def reset_profiles(path: Path = CONFIG_PATH) -> None:
    try:
        Path(path).unlink()
    except FileNotFoundError:
        pass
