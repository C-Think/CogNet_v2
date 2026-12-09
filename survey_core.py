"""Pure logic for the CogNet data-collection survey (no Streamlit here, so it can be unit-tested).

Fixes over v1
  * ILS scoring follows the standard Felder-Soloman key: item n measures
      n % 4 == 1 -> Active/Reflective, 2 -> Sensing/Intuitive, 3 -> Visual/Verbal, 0 -> Sequential/Global,
    and option (a) is ALWAYS the Active / Sensing / Visual / SEQUENTIAL pole.
    v1 scored (a) as +1 for "Global" (so its Global column was really a Sequential score) and put item 42
    (a Sensing/Intuitive item) on the Sequential/Global scale (12 vs 10 items).
  * The 44 raw answers are stored (ILS_Raw), so profiles can always be re-scored.
"""
import hashlib
import re
from typing import Dict, List, Optional

ITEMS = ['I understand something better after I (a) try it out. (b) think it through.', 'I would rather be considered (a) realistic. (b) innovative.', 'When I think about what I did yesterday, I am most likely to get (a) a picture. (b) words.', 'I tend to (a) understand details of a subject but may be fuzzy about its overall structure. (b) understand the overall structure but may be fuzzy about details.', 'When I am learning something new, it helps me to (a) talk about it. (b) think about it.', 'If I were a teacher, I would rather teach a course (a) that deals with facts and real life situations. (b) that deals with ideas and theories.', 'I prefer to get new information in (a) pictures, diagrams, graphs, or maps. (b) written directions or verbal information.', 'Once I understand (a) all the parts, I understand the whole thing. (b) the whole thing, I see how the parts fit.', 'In a study group working on difficult material, I am more likely to (a) jump in and contribute ideas. (b) sit back and listen.', 'I find it easier (a) to learn facts. (b) to learn concepts.', 'In a book with lots of pictures and charts, I am likely to (a) look over the pictures and charts carefully. (b) focus on the written text.', 'When I solve math problems (a) I usually work my way to the solutions one step at a time. (b) I often just see the solutions but then have to struggle to figure out the steps to get to them.', 'In classes I have taken (a) I have usually gotten to know many of the students. (b) I have rarely gotten to know many of the students.', 'In reading nonfiction, I prefer (a) something that teaches me new facts or tells me how to do something. (b) something that gives me new ideas to think about.', 'I like teachers (a) who put a lot of diagrams on the board. (b) who spend a lot of time explaining.', "When I'm analyzing a story or a novel (a) I think of the incidents and try to put them together to figure out the themes. (b) I just know what the themes are when I finish reading and then I have to go back and find the incidents that demonstrate them.", 'When I start a homework problem, I am more likely to (a) start working on the solution immediately. (b) try to fully understand the problem first.', 'I prefer the idea of (a) certainty. (b) theory.', 'I remember best (a) what I see. (b) what I hear.', 'It is more important to me that an instructor (a) lay out the material in clear sequential steps. (b) give me an overall picture and relate the material to other subjects.', 'I prefer to study (a) in a study group. (b) alone.', 'I am more likely to be considered (a) careful about the details of my work. (b) creative about how to do my work.', 'When I get directions to a new place, I prefer (a) a map. (b) written instructions.', "I learn (a) at a fairly regular pace. If I study hard, I'll 'get it.' (b) in fits and starts. I'll be totally confused and then suddenly it all 'clicks.'", "I would rather first (a) try things out. (b) think about how I'm going to do it.", 'When I am reading for enjoyment, I like writers to (a) clearly say what they mean. (b) say things in creative, interesting ways.', 'When I see a diagram or sketch in class, I am most likely to remember (a) the picture. (b) what the instructor said about it.', 'When considering a body of information, I am more likely to (a) focus on details and miss the big picture. (b) try to understand the big picture before getting into the details.', 'I more easily remember (a) something I have done. (b) something I have thought a lot about.', 'When I have to perform a task, I prefer to (a) master one way of doing it. (b) come up with new ways of doing it.', 'When someone is showing me data, I prefer (a) charts or graphs. (b) text summarizing the results.', 'When writing a paper, I am more likely to (a) work on (think about or write) the beginning of the paper and progress forward. (b) work on (think about or write) different parts of the paper and then order them.', "When I have to work on a group project, I first want to (a) have 'group brainstorming' where everyone contributes ideas. (b) brainstorm individually and then come together as a group to compare ideas.", 'I consider it higher praise to call someone (a) sensible. (b) imaginative.', 'When I meet people at a party, I am more likely to remember (a) what they looked like. (b) what they said about themselves.', 'When I am learning a new subject, I prefer to (a) stay focused on that subject, learning as much about it as I can. (b) try to make connections between that subject and related subjects.', 'I am more likely to be considered (a) outgoing. (b) reserved.', 'I prefer courses that emphasize (a) concrete material (facts, data). (b) abstract material (concepts, theories).', 'For entertainment, I would rather (a) watch television. (b) read a book.', 'Some teachers start their lectures with an outline of what they will cover. Such outlines are (a) somewhat helpful to me. (b) very helpful to me.', 'The idea of doing homework in groups, with one grade for the entire group, (a) appeals to me. (b) does not appeal to me.', 'When I am doing long calculations, (a) I tend to repeat all my steps and check my work carefully. (b) I find checking my work tiresome and have to force myself to do it.', 'I tend to picture places I have been (a) easily and fairly accurately. (b) with difficulty and without much detail.', 'When solving problems in a group, I would be more likely to (a) think of the steps in the solution process. (b) think of possible consequences or applications of the solution in a wide range of areas.']

assert len(ITEMS) == 44

DIM_OF_ITEM = {1: "ACT_REF", 2: "SEN_INT", 3: "VIS_VER", 0: "SEQ_GLO"}


def item_dimension(n: int) -> str:
    """n is 1-based."""
    return DIM_OF_ITEM[n % 4]


def score_ils(raw: str) -> Dict[str, float]:
    """raw: 44 characters of 'a'/'b'. Returns standard ILS scores and CogNet's 0-1 columns.

    For each dimension: score = (#a - #b) over its 11 items, in -11..+11 (odd).
    Positive = Active / Sensing / Visual / Sequential.
    CogNet columns: Visual, Sensing, Active = share towards the FIRST pole;
    Global = share towards GLOBAL, i.e. the (b) side of the Sequential/Global items."""
    raw = (raw or "").strip().lower()
    if len(raw) != 44 or set(raw) - {"a", "b"}:
        raise ValueError("ILS needs exactly 44 answers, each 'a' or 'b'")
    s = {"ACT_REF": 0, "SEN_INT": 0, "VIS_VER": 0, "SEQ_GLO": 0}
    for n, ch in enumerate(raw, start=1):
        s[item_dimension(n)] += 1 if ch == "a" else -1
    to01 = lambda v: (v + 11) / 22.0
    return {"ils_act_ref": s["ACT_REF"], "ils_sen_int": s["SEN_INT"], "ils_vis_ver": s["VIS_VER"],
            "ils_seq_glo": s["SEQ_GLO"],
            "visual": round(to01(s["VIS_VER"]), 4), "sensing": round(to01(s["SEN_INT"]), 4),
            "active": round(to01(s["ACT_REF"]), 4), "global": round(1.0 - to01(s["SEQ_GLO"]), 4)}


def split_item(text: str):
    stem = text.split("(a)")[0].strip()
    a, b = text.split("(a)")[1].split("(b)")
    return stem, a.strip(), b.strip()


# ------------------------------------------------------------------ course-feature items (factual, frequency scale)
FREQ = ["Never", "Rarely", "Sometimes", "Often", "Always"]
FREQ_VALUE = {k: i / 4 for i, k in enumerate(FREQ)}

FEATURE_ITEMS = {
    "C_vis": ["The instructor used diagrams, charts or figures to explain topics.",
              "Slides or lectures showed visual examples (flowcharts, visualisations, animations, videos).",
              "Course materials (notes, handouts) contained figures or diagrams."],
    "C_prac": ["The course had lab sessions or hands-on practical work.",
               "Assignments required building, implementing or programming something.",
               "Topics were linked to real-world projects, tools or case studies."],
    "C_struct": ["The course followed a published weekly plan or schedule.",
                 "Each topic built step by step on the previous one.",
                 "Classes started with clear objectives or an outline."],
}
ATTENTION_ITEM = "To show you are reading carefully, please select \"Often\" for this statement."
ATTENTION_ANSWER = "Often"


def feature_scores(answers: Dict[str, List[str]]) -> Dict[str, float]:
    """answers: {"C_vis": [3 frequency labels], ...} -> mean on 0-1."""
    out = {}
    for k, items in FEATURE_ITEMS.items():
        vals = answers.get(k) or []
        if len(vals) != len(items) or any(v not in FREQ_VALUE for v in vals):
            raise ValueError(f"{k}: answer all {len(items)} statements")
        out[k] = round(sum(FREQ_VALUE[v] for v in vals) / len(vals), 4)
    return out


# ------------------------------------------------------------------ grades
LETTER = {"A+": 4.0, "A": 4.0, "A-": 3.7, "B+": 3.3, "B": 3.0, "B-": 2.7, "C+": 2.3, "C": 2.0, "C-": 1.7,
          "D+": 1.3, "D": 1.0, "D-": 0.7, "F": 0.0}


def normalise_grade(value, fmt: str) -> float:
    """Returns 0-1. Raises ValueError for a missing or invalid grade (v1 silently saved 0.0)."""
    if value is None or (isinstance(value, str) and not value.strip()):
        raise ValueError("Enter your final grade")
    if fmt == "Percentage (0-100%)":
        v = float(value)
        if not 0 <= v <= 100:
            raise ValueError("Percentage must be 0-100")
        return round(v / 100.0, 4)
    if fmt == "4.0 GPA Scale":
        v = float(value)
        if not 0 <= v <= 4:
            raise ValueError("Grade points must be 0-4")
        return round(v / 4.0, 4)
    g = str(value).strip().upper()
    if g not in LETTER:
        raise ValueError("Letter grade must be one of " + ", ".join(LETTER))
    return round(LETTER[g] / 4.0, 4)


# ------------------------------------------------------------------ identity
def pseudonymise(student_id: str, university: str, salt: str) -> str:
    """Stable pseudonymous ID: the raw ID never reaches the sheet. Same ID + university -> same code."""
    key = f"{norm(university)}|{norm(student_id)}|{salt}".encode()
    return "S_" + hashlib.sha256(key).hexdigest()[:12]


def norm(s) -> str:
    return re.sub(r"\s+", " ", str(s or "").strip().lower())


def norm_course(name: str, code: str = "") -> str:
    return norm(name)


# ------------------------------------------------------------------ sheet schema
COLUMNS = [
    # CogNet-compatible core (same names as CogNet_Advisory_Data.csv)
    "Timestamp", "Student_ID", "University", "Degree", "Year", "GPA", "Course_Taken",
    "Visual", "Sensing", "Active", "Global", "C_vis", "C_prac", "C_struct", "Final_Grade", "Is_Real",
    # causal-design fields
    "Survey_Version", "Course_Code", "Term_Taken", "Instructor_Section", "Delivery_Mode", "Credit_Hours",
    "Syllabus_URL", "GPA_Timing", "Course_Completed",
    # raw measurements for re-scoring and audit
    "ILS_Raw", "ILS_Act_Ref", "ILS_Sen_Int", "ILS_Vis_Ver", "ILS_Seq_Glo", "Feature_Items_Raw",
    "Grade_Raw", "Grade_Format", "Attention_Check_Passed", "Consent", "Seconds_On_Form",
]


def build_row(d: Dict) -> List:
    return [d.get(c, "") for c in COLUMNS]


def validate(d: Dict) -> List[str]:
    errs = []
    if not d.get("Consent"):
        errs.append("Consent is required.")
    for k in ("Student_ID", "University", "Degree", "Course_Taken", "Term_Taken"):
        if not str(d.get(k, "")).strip():
            errs.append(f"{k.replace('_', ' ')} is required.")
    if len(str(d.get("Course_Taken", "")).strip()) < 4:
        errs.append("Course name must be at least 4 characters.")
    if d.get("GPA_Timing") != "first_semester":
        g = d.get("GPA")
        if g in (None, "") or not 0 <= float(g) <= 4:
            errs.append("Enter your CGPA at the START of that semester (0-4), or tick 'first semester'.")
    if str(d.get("Course_Completed")) != "yes":
        errs.append("Only completed courses with a final grade can be submitted.")
    return errs
