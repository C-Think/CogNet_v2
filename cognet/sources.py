"""Source detection and learning-resource catalogues (SECTION 2.5)."""
from typing import Dict, List, Tuple


# SECTION 2.5: SOURCE DETECTION
def get_country_domains(country: str) -> List[str]:
    m = {
        "Pakistan": ['.pk', '.edu.pk'], "USA": ['.us', '.edu'], "UK": ['.uk', '.ac.uk'],
        "Canada": ['.ca'], "Australia": ['.au', '.edu.au'], "India": ['.in', '.ac.in'],
        "Germany": ['.de'], "France": ['.fr'], "China": ['.cn', '.edu.cn'],
        "Japan": ['.jp', '.ac.jp'], "South Korea": ['.kr', '.ac.kr'],
        "Singapore": ['.sg', '.edu.sg'], "Malaysia": ['.my', '.edu.my'],
        "UAE": ['.ae', '.ac.ae'], "Saudi Arabia": ['.sa', '.edu.sa'],
        "Egypt": ['.eg', '.edu.eg'], "South Africa": ['.za', '.ac.za'],
        "Brazil": ['.br', '.edu.br'], "Mexico": ['.mx', '.edu.mx'],
        "Italy": ['.it'], "Spain": ['.es'], "Netherlands": ['.nl'],
        "Sweden": ['.se'], "Norway": ['.no'], "Russia": ['.ru'], "Other": []
    }
    return m.get(country, [])


def clean_source_url(url: str) -> str:
    if not url:
        return ""
    for p in ["Scraped from ", "Scraped from: ", "Scraped from - "]:
        if url.startswith(p):
            return url[len(p):].strip()
    return url.strip()


def detect_course_source(source_url: str, student_country: str,
                          student_university: str = None, tier: str = "") -> Tuple[str, str]:
    tier_map = {"provided": "Your own syllabus", "curated": "Curated typical outline (generic)", "library": "Local syllabus library",
                "reference": "Generic reference (Wikipedia)", "llm_outline": "Drafted typical outline (unverified)"}
    if tier in tier_map:
        return "tier_" + tier, tier_map[tier]
    if not source_url or source_url in ['Unknown',
                                         'Semantic estimation (no content found)',
                                         'Fallback']:
        return "semantic", "Semantic Estimation"
    sl = source_url.lower()
    cds = get_country_domains(student_country)
    uni_match = False
    if student_university:
        for part in student_university.lower().replace(' ', '').split(','):
            if part.strip() and part.strip() in sl:
                uni_match = True
                break
    if uni_match or any(d in sl for d in cds):
        return "regional", f"Regional ({student_country})"
    
    if sl.startswith("http"):
        return "international", "International (Foreign URL)"
        
    return "semantic", "Semantic Estimation"


def get_course_content_comparison(course_name: str, source_type: str, features: Dict) -> Dict:
    c = {
        "regional": {
            "format": "Detailed PDF syllabus",
            "structure": "12-16 weeks of weekly topics",
            "credit_hours": f"{features.get('credit_hours', '3+1')} (theory + lab)"
                if features.get('credit_hours', 'Unknown') != 'Unknown' else "Not specified",
            "lab_component": "1 credit hour lab" if str(features.get('credit_hours', '')).endswith('+1')
                else "No lab specified",
            "assessment": "Midterm, Final, Assignments, Lab Work",
            "textbook": "Specific local textbook references",
            "learning_style": "Structured, sequential, in-depth"
        },
        "international": {
            "format": "Brief HTML description",
            "structure": "4-6 modules (self-paced)",
            "credit_hours": "Not available",
            "lab_component": "Rarely specified",
            "assessment": "Quizzes, Projects",
            "textbook": "General recommendations",
            "learning_style": "Flexible, self-paced, broad overview"
        },
        "semantic": {
            "format": "No syllabus found",
            "structure": "Estimated from course name",
            "credit_hours": "Estimated", "lab_component": "Estimated",
            "assessment": "Estimated", "textbook": "Estimated",
            "learning_style": "Estimated"
        }
    }
    return c.get(source_type, c["semantic"])


def get_learning_resources(course_name: str) -> Dict[str, List[str]]:
    m = {
        "Computer Graphics": {
            "Coursera": ["Computer Graphics - UC San Diego", "Interactive Computer Graphics - Stanford"],
            "Udemy": ["Learn Computer Graphics with OpenGL", "Game Development & Computer Graphics"],
            "MIT OpenCourseWare": ["Computer Graphics (6.837)", "Introduction to Computer Graphics (6.856)"],
            "YouTube": ["The Cherno", "Two Minute Papers"]
        },
        "Artificial Intelligence": {
            "Coursera": ["AI for Everyone - Andrew Ng", "Machine Learning - Stanford"],
            "edX": ["Artificial Intelligence - Columbia", "Machine Learning - MIT"],
            "Udacity": ["Intro to Artificial Intelligence", "Deep Learning Nanodegree"],
            "Kaggle": ["Machine Learning Courses", "Data Science Courses"]
        },
        "Data Science": {
            "Coursera": ["Data Science - Johns Hopkins", "Python for Data Science - IBM"],
            "DataCamp": ["Data Scientist with Python", "Machine Learning Scientist"],
            "Kaggle": ["Intro to Data Science", "Machine Learning Courses"],
            "edX": ["Data Science - Harvard", "Analytics - MIT"]
        },
        "Data Structures & Algorithm": {
            "Coursera": ["Algorithms, Part I - Princeton", "Data Structures and Algorithms - UC San Diego"],
            "edX": ["Data Structures - MIT", "Algorithm Design and Analysis - Penn"],
            "Udemy": ["Master the Coding Interview: Data Structures + Algorithms"],
            "GeeksforGeeks": ["DSA Self Paced"]
        },
        "Theory of Automata": {
            "Coursera": ["Automata Theory - Stanford", "Introduction to Automata - IIT"],
            "edX": ["Automata Theory - MIT", "Formal Languages and Automata - TU Delft"],
            "Neso Academy": ["Theory of Computation Playlist"],
            "YouTube": ["Computer Science Theory - MIT OpenCourseWare"]
        },
        "Introduction to Data Science": {
            "Coursera": ["Data Science Specialization - Johns Hopkins", "Introduction to Data Science - IBM"],
            "edX": ["Data Science Essentials - Microsoft", "Introduction to Data Science - Harvard"],
            "DataCamp": ["Data Scientist with Python", "Data Science Fundamentals"],
            "Kaggle": ["Intro to Data Science"]
        },
        "Software Engineering": {
            "Coursera": ["Software Engineering - University of Alberta", "Software Development Lifecycle"],
            "edX": ["Software Engineering - MIT", "Agile Development - University of Virginia"],
            "Udemy": ["Software Engineering 101", "Agile & Scrum"]
        },
        "Computer Networks": {
            "Coursera": ["Computer Networks - University of Washington", "Network Security - Stanford"],
            "Udemy": ["The Complete Networking Fundamentals Course", "Cisco CCNA"],
            "Cisco Networking Academy": ["CCNA Introduction to Networks", "CCNA Switching"],
            "edX": ["Computer Networking - Georgia Tech", "Network Security - MIT"]
        }
    }
    return m.get(course_name, {
        "Coursera": [f"Search for courses related to {course_name}"],
        "Udemy": [f"Search for courses related to {course_name}"],
        "edX": [f"Search for courses related to {course_name}"]
    })


def get_learning_resources_with_urls(course_name: str) -> Dict[str, List[Tuple[str, str]]]:
    m = {
        "Computer Graphics": {
            "Coursera": [
                ("Computer Graphics - UC San Diego", "https://www.coursera.org/learn/computer-graphics"),
                ("Interactive Computer Graphics - Stanford", "https://www.coursera.org/learn/interactive-computer-graphics")
            ],
            "Udemy": [
                ("Learn Computer Graphics with OpenGL", "https://www.udemy.com/course/learn-computer-graphics-with-opengl/"),
                ("Game Development & Computer Graphics", "https://www.udemy.com/course/game-development-computer-graphics/")
            ],
            "MIT OpenCourseWare": [
                ("Computer Graphics (6.837)", "https://ocw.mit.edu/courses/6-837-computer-graphics-fall-2012/"),
                ("Introduction to Computer Graphics (6.856)", "https://ocw.mit.edu/courses/6-856-introduction-to-computer-graphics-fall-2015/")
            ],
            "YouTube": [
                ("The Cherno", "https://www.youtube.com/user/TheCherno"),
                ("Two Minute Papers", "https://www.youtube.com/user/keeroyz")
            ]
        },
        "Artificial Intelligence": {
            "Coursera": [
                ("AI for Everyone - Andrew Ng", "https://www.coursera.org/learn/ai-for-everyone"),
                ("Machine Learning - Stanford", "https://www.coursera.org/learn/machine-learning")
            ],
            "edX": [
                ("Artificial Intelligence - Columbia", "https://www.edx.org/course/artificial-intelligence-ai"),
                ("Machine Learning - MIT", "https://www.edx.org/course/machine-learning")
            ],
            "Udacity": [
                ("Intro to Artificial Intelligence", "https://www.udacity.com/course/intro-to-artificial-intelligence--cs271"),
                ("Deep Learning Nanodegree", "https://www.udacity.com/course/deep-learning-nanodegree--nd101")
            ],
            "Kaggle": [
                ("Machine Learning Courses", "https://www.kaggle.com/learn"),
                ("Data Science Courses", "https://www.kaggle.com/learn/data-science")
            ]
        },
        "Data Science": {
            "Coursera": [
                ("Data Science - Johns Hopkins", "https://www.coursera.org/specializations/jhu-data-science"),
                ("Python for Data Science - IBM", "https://www.coursera.org/learn/python-for-applied-data-science-ai")
            ],
            "DataCamp": [
                ("Data Scientist with Python", "https://www.datacamp.com/tracks/data-scientist-with-python"),
                ("Machine Learning Scientist", "https://www.datacamp.com/tracks/machine-learning-scientist-with-python")
            ],
            "Kaggle": [
                ("Intro to Data Science", "https://www.kaggle.com/learn/intro-to-data-science"),
                ("Machine Learning Courses", "https://www.kaggle.com/learn")
            ],
            "edX": [
                ("Data Science - Harvard", "https://www.edx.org/professional-certificate/harvardx-data-science"),
                ("Analytics - MIT", "https://www.edx.org/course/data-science-and-analytics")
            ]
        },
        "Data Structures & Algorithm": {
            "Coursera": [
                ("Algorithms, Part I - Princeton", "https://www.coursera.org/learn/algorithms-part1"),
                ("Data Structures and Algorithms - UC San Diego", "https://www.coursera.org/specializations/data-structures-algorithms")
            ],
            "edX": [
                ("Data Structures - MIT", "https://www.edx.org/course/data-structures"),
                ("Algorithm Design and Analysis - Penn", "https://www.edx.org/course/algorithm-design-and-analysis")
            ],
            "Udemy": [
                ("Master the Coding Interview", "https://www.udemy.com/course/master-the-coding-interview-data-structures-algorithms/")
            ],
            "GeeksforGeeks": [
                ("DSA Self Paced", "https://www.geeksforgeeks.org/courses/dsa-self-paced")
            ]
        },
        "Theory of Automata": {
            "Coursera": [
                ("Automata Theory - Stanford", "https://www.coursera.org/learn/automata"),
                ("Introduction to Automata - IIT", "https://www.coursera.org/learn/automata-theory")
            ],
            "edX": [
                ("Automata Theory - MIT", "https://www.edx.org/course/automata-theory"),
                ("Formal Languages and Automata - TU Delft", "https://www.edx.org/course/formal-languages-automata")
            ],
            "Neso Academy": [
                ("Theory of Computation Playlist", "https://www.youtube.com/playlist?list=PLBlnK6fEyqRgp46KUv4ZY69yXmpwKOIev")
            ],
            "YouTube": [
                ("MIT OpenCourseWare", "https://www.youtube.com/playlist?list=PLUl4u3cNGP60_UYpFj6C3tN0N_Tn2dAL6")
            ]
        },
        "Introduction to Data Science": {
            "Coursera": [
                ("Data Science Specialization - Johns Hopkins", "https://www.coursera.org/specializations/jhu-data-science"),
                ("Introduction to Data Science - IBM", "https://www.coursera.org/learn/what-is-data-science")
            ],
            "edX": [
                ("Data Science Essentials - Microsoft", "https://www.edx.org/course/data-science-essentials"),
                ("Introduction to Data Science - Harvard", "https://www.edx.org/course/data-science-introduction")
            ],
            "DataCamp": [
                ("Data Scientist with Python", "https://www.datacamp.com/tracks/data-scientist-with-python"),
                ("Data Science Fundamentals", "https://www.datacamp.com/courses/intro-to-data-science")
            ],
            "Kaggle": [
                ("Intro to Data Science", "https://www.kaggle.com/learn/intro-to-data-science")
            ]
        },
        "Computer Networks": {
            "Coursera": [
                ("Computer Networks - UW", "https://www.coursera.org/learn/computer-networking"),
                ("Network Security - Stanford", "https://www.coursera.org/learn/network-security")
            ],
            "Udemy": [
                ("Complete Networking Fundamentals", "https://www.udemy.com/course/complete-networking-fundamentals-course/"),
                ("Cisco CCNA", "https://www.udemy.com/course/ccna-200-301/")
            ],
            "Cisco Networking Academy": [
                ("CCNA Introduction to Networks", "https://www.netacad.com/courses/ccna-introduction-networks"),
                ("CCNA Switching", "https://www.netacad.com/courses/ccna-switching-routing-wireless-essentials")
            ],
            "edX": [
                ("Computer Networking - Georgia Tech", "https://www.edx.org/course/computer-networking"),
                ("Network Security - MIT", "https://www.edx.org/course/network-security")
            ]
        }
    }
    if course_name not in m:
        return {
            "Coursera": [(f"Search for {course_name}", f"https://www.coursera.org/search?query={course_name.replace(' ', '%20')}")],
            "Udemy": [(f"Search for {course_name}", f"https://www.udemy.com/courses/search/?q={course_name.replace(' ', '+')}")],
            "edX": [(f"Search for {course_name}", f"https://www.edx.org/search?q={course_name.replace(' ', '+')}")]
        }
    return m[course_name]


TIER_LABEL = {"provided": "your syllabus", "library": "local library syllabus", "curated": "curated typical outline (generic, not your university's)", "web": "web syllabus",
              "reference": "generic reference text (not an institution syllabus)",
              "llm_outline": "LLM-drafted outline (unverified)", "semantic": "semantic estimate (no content found)"}


def describe_source(raw: str, tier: str = "", maxlen: int = 80):
    """-> (text to show, evidence status). Weak tiers are labelled so they are never read as a verified syllabus."""
    src = clean_source_url(raw)
    shown = src if src.lower().startswith("http") else (src or "semantic estimate (no content found)")
    shown = shown if len(shown) <= maxlen else shown[:maxlen - 3] + "..."
    t = TIER_LABEL.get(tier, "")
    status = {"provided": "Verified (user-provided)", "library": "Verified (library)", "curated": "Typical outline (generic)", "web": "Web page (check it is a course outline)",
              "reference": "Generic reference only", "llm_outline": "Unverified (LLM-drafted)",
              "semantic": "No evidence"}.get(tier, "Cached PDF" if src.lower().startswith("http") else "No evidence")
    show_tag = t and not src.lower().startswith("http") and t.lower() not in shown.lower() and "unverified" not in shown.lower() and "generic reference" not in shown.lower()
    if tier == "web" and src.lower().split("?")[0].endswith(".pdf"):
        status = "Institution PDF"
    return (f"{shown} [{t}]" if show_tag else shown), status
